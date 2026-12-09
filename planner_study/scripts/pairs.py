"""For instances whose outcome differs: side-by-side programs + paired keyframe strips from the --gif recordings."""
import json, os, sys
from PIL import Image, ImageSequence
from pathlib import Path

W = Path(__file__).resolve().parents[1]
if len(sys.argv) != 3:
    sys.exit('Usage: pairs.py RUNS_DIR OUTPUT_DIR')
runs = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2]).resolve()
if output.exists() and any(output.iterdir()):
    sys.exit(f'Choose an empty output directory: {output}')
for n in ['OpenWineBottle_seed0_p2', 'LampOff_seed0_p0', 'PushButton_seed0_p0', 'TakeUmbrellaOutOfUmbrellaStand_seed0_p0']:
    d = f'{output}/{n}'; os.makedirs(d, exist_ok=True)
    rows = []
    for arm, pdir in [('original_replay', 'original'), ('sonnet', 'sonnet_programs')]:
        progs = json.load(open(f'{W}/{pdir}/{n}/programs.json'))
        r = json.load(open(f'{runs}/{arm}/{n}/result.json'))
        open(f'{d}/{arm}_programs.txt', 'w').write(f"# {arm}: outcome {r['outcome']} final_success {r['final_success']}\n\n" +
            '\n\n'.join(f"### {p['lmp']}  # Query: {p['query']}\n{p['code']}" for p in progs))
        g = f'{runs}/gif_pairs/{arm}__{n}/execution.gif'
        if os.path.exists(g):
            fr = [f.convert('RGB') for f in ImageSequence.Iterator(Image.open(g))]
            pick = [fr[round(i * (len(fr) - 1) / 5)] for i in range(6)]
            w, h = pick[0].size
            strip = Image.new('RGB', (w * 6, h))
            for i, f in enumerate(pick): strip.paste(f, (i * w, 0))
            rows.append(strip)
            os.symlink(g, f'{d}/{arm}_execution.gif') if not os.path.exists(f'{d}/{arm}_execution.gif') else None
    if len(rows) == 2:
        out = Image.new('RGB', (rows[0].width, rows[0].height * 2)); out.paste(rows[0], (0, 0)); out.paste(rows[1], (0, rows[0].height))
        out.save(f'{d}/keyframes_top_original_bottom_sonnet.png')
    print(n, len(rows), 'recordings')
