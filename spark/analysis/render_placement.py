"""Render scored LIBERO trials from the native SPARK trace and the native scorer's JSON."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


MOVING = {
    'dynamic/moving/frozen_direct': 'Frozen target',
    'dynamic/moving/retarget_cached_map': 'Retarget + cached map',
    'dynamic/moving/retarget_fresh_map': 'Retarget + refreshed map',
}
STATIC = {
    'baseline/ours': 'Original placement',
    'placement/geometry': 'Geometry alignment',
    'placement/controlled': 'Geometry + controlled descent',
}
PANEL_W, VIEW_H, HEAD_H, FOOT_H = 448, 168, 94, 82
DARK, INK, LIGHT = '#142934', '#122732', '#f6f8f7'


@dataclass
class Trial:
    """Native terminal score, timing, physical intervention and sampled RGB from the same trial."""

    label: str
    arm: str
    instruction: str
    trace_info: dict
    score: dict
    frame_paths: dict[int, Path]
    steps: list[int]


def read_trial(root: Path, arm: str, label: str, task: int, state: int) -> Trial:
    folder = root / arm / f'task{task}'
    manifest = root / 'official-resets.json'
    if not manifest.exists():
        manifest = root.parent / 'placement_eval' / 'official-resets.json'
    official = json.loads(manifest.read_text())[str(task)]
    if (folder / 'goal.json').is_file():
        raw = json.loads((folder / 'goal.json').read_text())
        (detail,) = raw['perturbations']['task']['task_details']
        if detail['task_id'] != task:
            raise ValueError(f'{folder} has the wrong task')
        (score,) = [row for row in detail['trial_meta'] if raw['trial_offset'] + row['trial'] == state]
        if detail['trials'][score['trial']] != score['success']:
            raise ValueError(f'{folder} has inconsistent outcome records')
    else:
        saved = json.loads((folder / 'episodes' / f'state{state:02d}.json').read_text())
        if saved['state'] != state:
            raise ValueError(f'{folder} has the wrong state')
        score = saved['trial_meta']
    if type(score['success']) is not bool or score['official_reset_sha256'] != official['states'][state]:
        raise ValueError(f'{folder} has an invalid native score or reset')
    trace_path = folder / 'trace' / f'T{state}.npz'
    with np.load(trace_path, allow_pickle=False) as data:
        info = json.loads(str(data['info']))
    if info['sample_error'] or info['final_timestep'] != 10 + score['sim_steps']:
        raise ValueError(f'Inconsistent simulator control clock or incomplete trace at {trace_path}')
    files = {int(p.stem): p for p in trace_path.with_suffix('').glob('*.jpg')}
    if not files or max(files) > info['final_timestep']:
        raise ValueError(f'Missing or mismatched native RGB record for {trace_path}')
    return Trial(label, arm, official['instruction'].strip(), info, score, files, sorted(files))


def draw_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], label: str, font, color=INK) -> None:
    draw.text(xy, label, font=font, fill=color)


def frame_canvas(trials: list[Trial], clock: int, title: str, fonts: list) -> Image.Image:
    width = PANEL_W * len(trials)
    image = Image.new('RGB', (width, HEAD_H + VIEW_H + FOOT_H), LIGHT)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width, 53), fill=DARK)
    draw_text(draw, (12, 6), title, fonts[2], color='white')
    draw_text(draw, (12, 31), f'Control {clock}   ·   External and wrist camera views', fonts[0], color='#d4e6e9')
    for i, item in enumerate(trials):
        x = i * PANEL_W
        draw_text(draw, (x + 12, 64), item.label, fonts[1])
        index = bisect_right(item.steps, clock) - 1
        if index >= 0:
            t = item.steps[index]
            with Image.open(item.frame_paths[t]) as view:
                if view.width <= 1.7 * view.height or view.width % 2:
                    raise ValueError('Expected a side-by-side pair of external and wrist views')
                tile = ImageOps.contain(view, (PANEL_W, VIEW_H), Image.Resampling.LANCZOS)
                image.paste(tile, (x + (PANEL_W - tile.width) // 2, HEAD_H + (VIEW_H - tile.height) // 2))
        else:
            draw_text(draw, (x + 12, HEAD_H + 20), 'Waiting for first sampled view', fonts[0])
        end = item.trace_info['final_timestep']
        y = HEAD_H + VIEW_H + 5
        event = item.score.get('bowl_shift')
        if event is not None:
            if event['triggered'] and clock > event['sim_step']:
                cm = 100 * np.linalg.norm(np.array(event['after_xyz']) - event['before_xyz'])
                obs = f'Bowl shifted {cm:.1f} cm at control {event["sim_step"]}'
            elif clock < end:
                obs = 'Before bowl shift'
            else:
                obs = 'Bowl shift never triggered' if not event['triggered'] else 'Bowl shift at final control'
            draw_text(draw, (x + 12, y), obs, fonts[0])
        y += 23
        if clock >= end:
            status = 'Success' if item.score['success'] else 'Failure'
            color = '#00654e' if item.score['success'] else '#97372e'
            draw_text(draw, (x + 12, y), f'{status} at control {end}', fonts[1], color=color)
        else:
            draw_text(draw, (x + 12, y), 'In progress', fonts[0])
        sampled = f'Camera frame {item.steps[index]}' if index >= 0 else 'No frame yet'
        draw_text(draw, (x + 12, y + 26), sampled, fonts[0], color='#425763')
    return image


def shift_views(trials: list[Trial], path: Path, title: str, fonts: list) -> bool:
    """Use each arm's own recorded control to show what its external camera saw at the shift."""
    if not any(t.score.get('bowl_shift', {}).get('triggered') for t in trials):
        return False
    width, header, still = len(trials) * PANEL_W, 90, 310
    sheet = Image.new('RGB', (width, header + 2 * (still + 28)), LIGHT)
    d = ImageDraw.Draw(sheet)
    d.rectangle((0, 0, width, 56), fill=DARK)
    draw_text(d, (12, 6), title, fonts[2], color='white')
    draw_text(d, (12, 32), 'External camera before and after each run’s bowl shift', fonts[0], color='white')
    for i, t in enumerate(trials):
        x = i * PANEL_W
        draw_text(d, (x + 10, 66), t.label, fonts[1])
        event = t.score.get('bowl_shift', {})
        if not event.get('triggered'):
            draw_text(d, (x + 10, header + 20), 'Checkpoint never reached', fonts[0])
            continue
        index = bisect_right(t.steps, event['sim_step'])
        for row, j in enumerate((index - 1, index)):
            y = header + row * (still + 28)
            if not 0 <= j < len(t.steps):
                draw_text(d, (x + 10, y + 20), 'No sampled view on this side of the checkpoint', fonts[0])
                continue
            step = t.steps[j]
            with Image.open(t.frame_paths[step]) as view:
                external = view.crop((0, 0, view.width // 2, view.height))
                tile = ImageOps.contain(external, (PANEL_W, still), Image.Resampling.LANCZOS)
                sheet.paste(tile, (x + (PANEL_W - tile.width) // 2, y + (still - tile.height) // 2))
            when = 'Before' if row == 0 else 'After'
            draw_text(d, (x + 10, y + still + 3), f'{when}  ·  Camera {step}  ·  Shift at {event["sim_step"]}', fonts[0])
    sheet.save(path)
    return True


def render(root: Path, out: Path, arms: dict[str, str], task: int, state: int) -> dict:
    trials = [read_trial(root, arm, label, task, state) for arm, label in arms.items()]
    if len({t.instruction for t in trials}) != 1:
        raise ValueError('Instructions differ across arms')
    if any(t.trace_info['body_names'] != trials[0].trace_info['body_names'] or not np.allclose(
        t.trace_info['initial_bodies'], trials[0].trace_info['initial_bodies'], atol=1e-5, rtol=0
    ) for t in trials[1:]):
        raise ValueError('Starting object positions differ by over 0.01 mm across arms')
    out.mkdir(exist_ok=True, parents=True)
    fonts = [ImageFont.truetype('DejaVuSans.ttf', 15), ImageFont.truetype('DejaVuSans-Bold.ttf', 17),
             ImageFont.truetype('DejaVuSans-Bold.ttf', 20)]
    instruction = trials[0].instruction.capitalize().rstrip('.')
    title = f'Goal task {task}   ·   State {state}   ·   {instruction}'
    end = max(t.trace_info['final_timestep'] for t in trials)
    video = out / 'comparison.mp4'
    width, height = PANEL_W * len(trials), HEAD_H + VIEW_H + FOOT_H
    args = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
            '-s', f'{width}x{height}', '-r', '12', '-i', 'pipe:0', '-c:v', 'libx264', '-threads', '2',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(video)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        for step in range(10, end, 5):
            proc.stdin.write(frame_canvas(trials, step, title, fonts).tobytes())
        final = frame_canvas(trials, end, title, fonts)
        final.save(out / 'last-sampled-views.png')
        proc.stdin.write(final.tobytes() * 10)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f'Video encoding failed: {video}')
    shift_snapshot = shift_views(trials, out / 'bowl-shift.png', title, fonts)
    meta = {
        'shift_snapshot': shift_snapshot,
        'task': task, 'state': state, 'instruction': instruction,
        'official_reset_sha256': trials[0].score['official_reset_sha256'],
        'clock': 'Shared simulator control clock. Each panel displays the most recent sampled view.',
        'arms': [dict(arm=t.arm, success=t.score['success'], terminal_control=t.trace_info['final_timestep'],
                      final_rgb_control=t.steps[-1], frames=len(t.steps), shift=t.score.get('bowl_shift'),
                      transit=t.score.get('bowl_transits', []),
                      maps=t.score.get('avoidance_maps', [])) for t in trials],
    }
    (out / 'scores.json').write_text(json.dumps(meta, indent=2, allow_nan=False) + '\n')
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--state', type=int, default=25)
    parser.add_argument('--tasks', type=int, nargs='+', choices=(2, 6, 9), default=[2, 6, 9])
    parser.add_argument('--supplemental-static-bowls', action='store_true',
                        help='Render both retrospective static bowl examples into a separate index.')
    args = parser.parse_args()
    media = args.root / 'media'
    lines = ['# Scored placement recordings', '', 'These recordings show the first scheduled state for '
             'each listed task. The two camera images in each panel come directly '
             'from the scored simulator run. Panels share the simulator clock and hold their latest '
             'sampled image after their own episode ends.', '',
             '| Condition | Task | State | Native terminal outcomes (left to right) | Record |',
             '|---|---:|---:|---|---|']
    if args.supplemental_static_bowls:
        lines[0] = '# Supplemental static bowl recordings'
        lines[2] = ('These two comparisons were selected after scoring to illustrate the static bowl result. '
                    'They show the first official state of both bowl task IDs, using RGB directly from '
                    'the originally scored episodes. The preselected static rack example appears in '
                    'the [main recording index](README.md).')
    tasks = (2, 6) if args.supplemental_static_bowls else args.tasks
    for task in tasks:
        phase, arms = ('static', STATIC) if task == 9 or args.supplemental_static_bowls else ('moving', MOVING)
        destination = f'{phase}-t{task}-s{args.state}'
        meta = render(args.root, media / destination, arms, task, args.state)
        statuses = ', '.join(f"{arms[r['arm']]} {'passes' if r['success'] else 'fails'}" for r in meta['arms'])
        shift_link = f' · [Bowl shift]({destination}/bowl-shift.png)' if meta['shift_snapshot'] else ''
        lines.append(f'| {phase.title()} | {task} | {args.state} | {statuses} | '
                     f'[Video]({destination}/comparison.mp4) · [Last camera views]({destination}/last-sampled-views.png)'
                     f' · [Scored endpoints]({destination}/scores.json){shift_link} |')
    index = 'static-bowl-examples.md' if args.supplemental_static_bowls else 'README.md'
    (media / index).write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
