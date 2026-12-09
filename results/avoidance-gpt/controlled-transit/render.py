"""Render paired fixed-camera records. Requires ffmpeg on PATH."""
from bisect import bisect_right
import csv
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont


def main():
    source = Path(__file__).resolve().parent / 'across-bottle'
    records = json.loads((source / 'measurement.json').read_text())
    arms = [records['direct'], records['map_on']]
    frames = []
    contact_steps = []
    for arm in arms:
        paths = sorted((source / (arm['arm'] + '-frames')).glob('*.jpg'))
        frames.append({int(p.stem): p for p in paths})
        with (source / (arm['arm'] + '-trace.csv')).open() as f:
            contact_steps.append([int(float(r['physics_step'])) for r in csv.DictReader(f)
                                  if int(float(r['robot_bottle_contact']))])
    sizes = (920, 458)
    output = source / 'comparison.mp4'
    command = ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '920x458',
               '-r', '5', '-i', 'pipe:0', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output)]
    regular = ImageFont.truetype('DejaVuSans.ttf', 16)
    heading = ImageFont.truetype('DejaVuSans-Bold.ttf', 21)
    keys = [sorted(f) for f in frames]
    end = max(k[-1] for k in keys)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        ticks = list(range(0, end, 4)) + [end] * 8
        for t in ticks:
            im = Image.new('RGB', sizes, '#14212d')
            d = ImageDraw.Draw(im)
            d.text((12, 6), 'Crossing the same wine bottle with an empty gripper', font=heading)
            d.text((12, 35), 'LIBERO native transit test  |  Same start and target  |  Original bottle position', font=regular)
            for i, arm in enumerate(arms):
                x = i * 460
                stamp = keys[i][bisect_right(keys[i], t) - 1]
                hits = bisect_right(contact_steps[i], stamp * 25)
                label = ['Direct SPARK', 'SPARK with voxel map'][i]
                d.text((x + 10, 65), label, font=regular, fill='#a9e3e9')
                with Image.open(frames[i][stamp]) as camera:
                    # Identical fixed-camera crop to make the hand and bottle easier to see.
                    panel = camera.crop((64, 16, 256, 160)).resize((460, 345), Image.Resampling.LANCZOS)
                im.paste(panel, (x, 88))
                d.text((x + 10, 435), f'Control step {stamp}   |   {hits} physics steps in contact', font=regular)
            encoder.stdin.write(im.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('ffmpeg failed')


if __name__ == '__main__':
    main()
