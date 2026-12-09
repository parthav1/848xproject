"""Render synchronized RGB recordings of preselected moving-destination episodes."""
from __future__ import annotations

import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont


ARM_LABELS = {
    'stale': 'Resume original path',
    'native': 'SPARK scene monitor',
    'track': 'Track destination in RGB-D',
    'sol': 'GPT-6.2 Sol image update',
    'astra': 'GPT-6.2 Astra image update',
    'full': 'GPT-6.2 Sol full replan',
}
PANEL_W, PANEL_H = 480, 443
HEAD_H = 78
LIGHT = '#f8fafc'
BG = '#162630'
TEXT = '#e7f1f4'


def read_run(case: Path, condition: str, arm: str) -> tuple[dict, dict]:
    directory = case / condition / arm
    data = json.loads((directory / 'episode.json').read_text())
    frames = {int(path.stem): path for path in (directory/'frames').glob('*.jpg')}
    if not frames or max(frames) != data['steps'] or data['arm'] != arm or data['condition'] != condition:
        raise ValueError(f'Missing final RGB frame or incompatible result in {directory}')
    return data, frames


def labels(record: dict, step: int) -> tuple[str, str]:
    scene = record['scene']
    start, end = scene.get('control_before'), scene.get('control_after')
    if not scene['triggered'] or step <= start:
        event = 'Before interruption' if scene['triggered'] or step < record['steps'] else 'Interruption never reached'
    elif step < end:
        event = 'Paused · destination moved' if scene.get('applied') else 'Paused · no shift applied'
    elif scene.get('applied'):
        event = f'Destination moved at step {start}'
    else:
        event = f'Paused at step {start} · no shift applied'
    if step == record['steps']:
        result = 'Terminal success' if record['success'] else 'Terminal failure'
    else:
        result = 'In progress'
    return event, result


def show_interruption(record: dict, frames: dict, output: Path) -> None:
    """Pair the last saved view before the pause with the first saved view after it."""
    scene = record['scene']
    if not scene['triggered']:
        return
    start, end = scene['control_before'], scene['control_after']
    before = max(t for t in frames if t <= start)
    after = min(t for t in frames if t >= end)
    sheet = Image.new('RGB', (2*PANEL_W, 453), BG)
    draw = ImageDraw.Draw(sheet)
    normal = ImageFont.truetype('DejaVuSans.ttf', 18)
    title = ImageFont.truetype('DejaVuSans-Bold.ttf', 21)
    draw.text((10, 8), record['instruction'].rstrip('.').capitalize(), font=title, fill=LIGHT)
    distance = math.hypot(*scene['actual_delta_xy_m'])*100
    draw.text((10, 39), f"{record['case']}   |   Measured destination movement {distance:.1f} cm",
              font=normal, fill=TEXT)
    for i, (t, caption) in enumerate(((before, 'Last frame before interruption'), (after, 'First frame after pause'))):
        with Image.open(frames[t]) as image:
            sheet.paste(image.resize((PANEL_W, 360), Image.Resampling.LANCZOS), (i*PANEL_W, 66))
        draw.text((i*PANEL_W + 8, 429), f'{caption}   |   Step {t}', font=normal, fill=TEXT)
    sheet.save(output/'interruption.png')


def render(case: Path, condition: str, arms: list[str], output: Path, name: str,
           arm_labels: dict[str, str] | None = None) -> None:
    arm_labels = ARM_LABELS if arm_labels is None else arm_labels
    records = [read_run(case, condition, arm) for arm in arms]
    ids = {r['init_sha256'] for r, _ in records}
    instructions = {r['instruction'] for r, _ in records}
    if len(ids) != 1 or len(instructions) != 1:
        raise ValueError('Comparison arms must agree on the initial state and instruction')
    data = records[0][0]
    steps = [sorted(frames) for _, frames in records]
    fonts = [ImageFont.truetype('DejaVuSans.ttf', s) for s in (17, 19)]
    title_font = ImageFont.truetype('DejaVuSans-Bold.ttf', 22)
    heading_font = ImageFont.truetype('DejaVuSans-Bold.ttf', 19)
    columns = 2 if len(arms) == 4 else len(arms)
    rows = (len(arms) + columns - 1) // columns
    width, height = PANEL_W * columns, HEAD_H + PANEL_H * rows
    height += height % 2
    all_steps = sorted(set().union(*steps))
    output.mkdir(parents=True, exist_ok=True)
    video, still = output / (name + '.mp4'), output / (name + '-terminal.png')
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', f'{width}x{height}', '-r', '8', '-i', 'pipe:0', '-c:v', 'libx264', '-threads', '2',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(video)]
    last_seen = [None] * len(records)
    cached = [None] * len(records)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for clock in all_steps:
            canvas = Image.new('RGB', (width, height), BG)
            draw = ImageDraw.Draw(canvas)
            draw.text((10, 6), f"{data['instruction'].rstrip('.').capitalize()}", fill=LIGHT, font=title_font)
            phase = 'moving destination' if condition == 'shift' else 'pause control'
            draw.text((10, 44), f"{data['case']}   |   {phase}   |   Simulator control {clock}",
                      fill='#b9d6df', font=fonts[0])
            for i, (record, frames) in enumerate(records):
                x, y = i % columns * PANEL_W, HEAD_H + i // columns * PANEL_H
                step = steps[i][max(0, bisect_right(steps[i], clock)-1)]
                if step != last_seen[i]:
                    with Image.open(frames[step]) as img:
                        cached[i] = img.convert('RGB').resize((PANEL_W, 360), Image.Resampling.LANCZOS)
                    last_seen[i] = step
                draw.text((x+8, y+3), arm_labels[record['arm']], fill=LIGHT, font=heading_font)
                canvas.paste(cached[i], (x, y+28))
                event, outcome = labels(record, step)
                draw.text((x+8, y+393), event, font=fonts[0], fill=TEXT)
                color = {'Terminal success':'#84e0b2','Terminal failure':'#ffaaa5'}.get(outcome, TEXT)
                draw.text((x+8, y+415), f'Step {step}   |   {outcome}', font=fonts[0], fill=color)
            encoded = canvas.tobytes()
            proc.stdin.write(encoded)
        for _ in range(12):
            proc.stdin.write(encoded)
        canvas.save(still)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f'ffmpeg failed for {video}')
    meta = {key: data[key] for key in ('case', 'instruction', 'condition', 'state', 'init_sha256')}
    meta['synchronization'] = 'Shared simulation control clock, latest real RGB frame at or before each control.'
    meta['arms'] = [{
        'arm': r['arm'], 'success': r['success'], 'final_control': r['steps'], 'frames': len(frames),
        'interrupted': r['scene']['triggered'], 'shift_applied': r['scene'].get('applied', False),
        'pause_start': r['scene'].get('control_before'), 'pause_end': r['scene'].get('control_after'),
        'prefix_actions_sha256': r['native'].get('prefix_actions_sha256'),
    } for r, frames in records]
    (output/(name+'.json')).write_text(json.dumps(meta, indent=2)+'\n')
    if 'track' in arms:
        show_interruption(*records[arms.index('track')], output)


def render_confirmation(root: Path, output: Path, manifest: Path) -> None:
    """Render the first scheduled state for every pair in the frozen experiment manifest."""
    cases = json.loads(manifest.read_text())['cases']
    rows = []
    for case in cases:
        task = f"{case['data_suite']}-t{case['task_id']}"
        state = case['evaluation_states'][0]
        episode = root/'confirm'/task/f's{state}'
        name = f'{task}-s{state}'
        folder = output/name
        render(episode, 'shift', ['stale', 'native', 'track', 'sol'], folder, 'comparison')
        render(episode, 'shift', ['sol', 'astra', 'full'], folder, 'frontier')
        saved = {}
        for section in ('comparison', 'frontier'):
            doc = json.loads((folder/(section+'.json')).read_text())
            saved.update({record['arm']: record for record in doc['arms']})
        outcomes = ' | '.join('Pass' if saved[arm]['success'] else 'Fail' for arm in ARM_LABELS)
        links = f'[Comparison]({name}/comparison.mp4) · [Frontier]({name}/frontier.mp4) · [Final frames]({name}/comparison-terminal.png)'
        if (folder/'interruption.png').exists():
            links += f' · [Shift]({name}/interruption.png)'
        rows.append(f"| {doc['instruction']} | {outcomes} | {links} |")
    lines = [
        '# Confirmation recordings', '',
        'These are the first scheduled official states for all four task pairs. The terminal outcomes below '
        'include episodes that ended before reaching the interruption. The camera panels share a simulator '
        'control-step clock. Each panel stops at its own scored frame.', '',
        '| Official state 25 | Original path | Native monitor | RGB-D tracker | Sol image update | Astra image update | Full Sol replan | Footage |',
        '|---|---|---|---|---|---|---|---|', *rows, '',
        'Each case directory includes timing, prefix-action hashes and scores in comparison.json and frontier.json.',
    ]
    (output/'README.md').write_text('\n'.join(lines)+'\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', type=Path, help='Case containing a shift/ or pause/ directory')
    parser.add_argument('output', type=Path)
    parser.add_argument('--condition', choices=('shift','pause'), default='shift')
    parser.add_argument('--arms', nargs='+', choices=ARM_LABELS, default=['stale', 'native', 'track', 'sol'])
    parser.add_argument('--name', default='comparison')
    parser.add_argument('--manifest', type=Path, help='Render the first confirmation state of every manifest pair')
    args = parser.parse_args()
    if args.manifest:
        render_confirmation(args.case, args.output, args.manifest)
        return
    if len(args.arms) not in (2, 3, 4) or len(set(args.arms)) != len(args.arms):
        parser.error('Select two to four distinct arms')
    render(args.case, args.condition, args.arms, args.output, args.name)


if __name__ == '__main__':
    main()
