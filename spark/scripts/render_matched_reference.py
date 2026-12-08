"""Compare native RGB recordings using each simulator's elapsed control steps."""
from __future__ import annotations

import argparse
from bisect import bisect_right
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('skill_results', type=Path)
    args = parser.parse_args()
    ref = json.loads((args.reference / 'reference.json').read_text())
    task, state = ref['task'], ref['state']
    skill_stem = args.skill_results / f'task{task}-state{state}'
    skill = json.loads(skill_stem.with_suffix('.json').read_text())
    log = json.loads((args.reference / 'goal.json').read_text())
    native, = log['perturbations']['task']['task_details']
    outcome, = native['trials']
    trial, = native['trial_meta']
    if ('error' in trial or native['task_id'] != task or log['trial_offset'] != state
            or outcome != ref['terminal_success'] or skill['init_state_sha256'] != ref['init_state_sha256']
            or ref['instruction'].lower() != skill['instruction'].lower()):
        raise ValueError('Mismatched episode, incomplete native execution, or inconsistent score')

    frames = [{int(p.stem): p for p in (args.reference / 'trace' / f'T{state}').glob('*.jpg')},
              {int(p.stem): p for p in skill_stem.glob('*.jpg')}]
    if not all(frames):
        raise ValueError('Missing camera recording')
    steps = [ref['terminal_step'], skill['controls']]
    frames[0][steps[0]] = args.reference / 'terminal.jpg'
    if max(frames[1]) != steps[1]:
        raise ValueError('Skill recording lacks terminal frame')
    order = [sorted(f) for f in frames]
    start = max(s[0] for s in order)
    stop = max(steps)
    captions = ['Historical SPARK + Qwen', 'SPARK + camera-guided skill']
    passed = [outcome, skill['success']]
    video = args.reference / 'comparison.mp4'
    bold = ImageFont.truetype('DejaVuSans-Bold.ttf', 22)
    font = ImageFont.truetype('DejaVuSans.ttf', 18)
    size = (1008, 498)
    command = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s', '1008x498', '-r', '12', '-i', '-', '-c:v', 'libx264', '-crf', '19',
               '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(video)]
    # Share a control clock. Hold the last recorded image when one run ends earlier.
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for t in [*range(start, stop, 4), *([stop] * 18)]:
            slide = Image.new('RGB', size, '#f4f6f7')
            draw = ImageDraw.Draw(slide)
            draw.text((12, 8), ref['instruction'].strip('.').capitalize(), font=bold, fill='#172a36')
            draw.text((12, 39), f'LIBERO-PRO Goal  /  Task {task}  /  Official initial state {state}',
                      font=font, fill='#405663')
            for i in range(2):
                x = 12 + i * 504
                draw.text((x, 76), captions[i], font=bold, fill='#172a36')
                stamp = order[i][bisect_right(order[i], t) - 1]
                path = frames[i][stamp]
                with Image.open(path) as shot:
                    # Native trace stacks the external and wrist cameras horizontally.
                    if i == 0 and path.name != 'terminal.jpg':
                        if shot.width != 2 * ref['config']['cam_width']:
                            raise ValueError(f'Unexpected camera layout in {path}')
                        shot = shot.crop((0, 0, shot.width // 2, shot.height))
                    slide.paste(shot.resize((480, 360), Image.Resampling.LANCZOS), (x, 106))
                label = f'Step {stamp}'
                if t >= steps[i]:
                    label += '   /   Terminal ' + ('success' if passed[i] else 'failure')
                draw.text((x, 470), label, font=font, fill='#172a36')
            proc.stdin.write(slide.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('ffmpeg could not encode comparison')
    slide.save(args.reference / 'terminal-comparison.png')
    meta = {'task': task, 'state': state, 'instruction': ref['instruction'],
            'init_state_sha256': ref['init_state_sha256'], 'horizon': ref['horizon'],
            'historical_success': outcome, 'skill_success': passed[1], 'historical_controls': steps[0],
            'skill_controls': steps[1], 'skill_fingerprint': skill['fingerprint'],
            'frame_selection': 'Simultaneous control time; preceding captured frame; terminal frames held.',
            'first_shown_step': start, 'control_steps_per_frame': 4, 'fps': 12, 'openai_cost_usd': 0}
    (args.reference / 'comparison.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    main()
