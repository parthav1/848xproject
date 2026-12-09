"""Combine real RGB recordings from the first evaluation state of each selected task."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('video', type=Path)
    parser.add_argument('tasks', nargs='+', type=int)
    args = parser.parse_args()
    panels = []
    for task in args.tasks:
        stem = args.run / f'task{task}-state25'
        result = json.loads(stem.with_suffix('.json').read_text())
        paths = {int(p.stem): p for p in stem.glob('*.jpg')}
        steps = sorted(paths)
        if steps[-1] != result['controls']:
            raise ValueError(f'Incomplete recording at {stem}')
        panels.append((result, paths, steps))
    columns = 2 if len(panels) == 4 else len(panels)
    rows = (len(panels) + columns - 1) // columns
    width, height = 400 * columns, 48 + 357 * rows
    height += height % 2
    video = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
             '-s', f'{width}x{height}', '-r', '12', '-i', 'pipe:0', '-c:v', 'libx264', '-pix_fmt',
             'yuv420p', '-movflags', '+faststart', str(args.video)]
    font = ImageFont.truetype('DejaVuSans.ttf', 15)
    bold = ImageFont.truetype('DejaVuSans-Bold.ttf', 19)
    end = max(p[2][-1] for p in panels)
    with subprocess.Popen(video, stdin=subprocess.PIPE) as encoder:
        for t in [11] + list(range(15, end, 5)) + [end] * 15:
            im = Image.new('RGB', (width, height), '#14212d')
            draw = ImageDraw.Draw(im)
            draw.text((10, 13), 'LIBERO-PRO Goal    |    Official state 25    |    Camera-guided skills',
                      font=bold, fill='white')
            for i, (result, paths, steps) in enumerate(panels):
                x, y = (i % columns) * 400, 48 + i // columns * 357
                stamp = steps[bisect_right(steps, t) - 1]
                draw.text((x + 8, y + 3), result['instruction'].capitalize(), font=font, fill='#bde3e9')
                with Image.open(paths[stamp]) as frame:
                    im.paste(frame.resize((400, 300), Image.Resampling.LANCZOS), (x, y + 27))
                label = f'Task {result["task"]}   |   Control step {stamp}'
                if stamp == steps[-1]:
                    label += '   |   ' + ('Passed' if result['success'] else 'Failed')
                draw.text((x + 8, y + 332), label, font=font, fill='white')
            encoder.stdin.write(im.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Video encoding failed')


if __name__ == '__main__':
    main()
