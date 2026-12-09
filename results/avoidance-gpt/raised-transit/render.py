"""Render the three synchronized camera recordings from state 0."""
import csv
import json
import subprocess
from bisect import bisect_right
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main() -> None:
    root = Path(__file__).resolve().parent
    panels = []
    for method, label in [('direct', 'Direct approach'), ('map', 'Voxel map'), ('raised', 'Lift, cross, lower')]:
        run = root / 'state-0' / method
        result = json.loads((run / 'measurement.json').read_text())
        frames = {int(p.stem): p for p in (run / 'frames').glob('*.jpg')}
        with (run / 'trace.csv').open() as stream:
            trace = list(csv.DictReader(stream))
        hit_steps = [int(row['step']) for row in trace if int(row['bottle_contact'])]
        substeps, remainder = divmod(result['transit_physics_steps'], result['transit_controls'])
        if remainder or len(trace) != max(frames) * substeps:
            raise ValueError(f'Frame and physics clocks disagree for {method}')
        panels.append((label, frames, sorted(frames), trace, hit_steps, substeps, result))

    regular = ImageFont.truetype('DejaVuSans.ttf', 16)
    bold = ImageFont.truetype('DejaVuSans-Bold.ttf', 20)
    max_step = max(keys[-1] for _, _, keys, *_ in panels)
    ticks = list(range(0, max_step, 4)) + [max_step] * 8
    command = ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s', '1260x462', '-r', '5', '-i', 'pipe:0', '-c:v', 'libx264', '-pix_fmt',
               'yuv420p', '-movflags', '+faststart', str(root / 'comparison.mp4')]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for tick in ticks:
            im = Image.new('RGB', (1260, 462), '#192632')
            draw = ImageDraw.Draw(im)
            draw.text((12, 7), 'Does lifting the hand keep the bottle upright?', font=bold, fill='white')
            draw.text((12, 35), 'LIBERO Goal, state 0   |   Same open gripper, starting pose and target   |   Synchronized simulator time',
                      font=regular, fill='#c8d3dc')
            for i, (label, frames, keys, trace, hits, substeps, rec) in enumerate(panels):
                x = i * 420
                stamp = keys[bisect_right(keys, tick) - 1]
                step = stamp * substeps
                with Image.open(frames[stamp]) as shot:
                    crop = shot.crop((55, 0, 279, 168)).resize((420, 315), Image.Resampling.LANCZOS)
                im.paste(crop, (x, 91))
                draw.text((x + 12, 65), label, font=bold, fill='white')
                tilt = float(trace[step - 1]['bottle_tilt_deg']) if step else rec['start_bottle_tilt_deg']
                count = bisect_right(hits, step)
                elapsed = step * rec['physics_step_s']
                status = '   |   Final frame' if stamp == keys[-1] else ''
                draw.text((x + 12, 410), f'Bottle tilt {tilt:.0f}°   |   {elapsed:.1f} s{status}',
                          font=regular, fill='white')
                draw.text((x + 12, 435), f'Physics steps with bottle contact: {count}',
                          font=regular, fill='#ffc697' if count else '#9edee0')
            encoder.stdin.write(im.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Could not encode the comparison video')


if __name__ == '__main__':
    main()
