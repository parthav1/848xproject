"""grounding_outcome.png + keyframe strips + animated WebP from the real trace frames (no edits besides labels)."""
import json, glob
from PIL import Image, ImageDraw, ImageFont
R = '/fs/gamma-projects/FFD3D/Junhui/spark_research/results'
OUT = '/fs/gamma-projects/FFD3D/Junhui/project_overview/v2/media_grounding'
F = lambda s, b=False: ImageFont.truetype('/usr/share/fonts/dejavu-sans-fonts/DejaVuSans%s.ttf' % ('-Bold' if b else ''), s)
CASES = [  # (state, [(method, run dir, trial index)])
    (33, [('Original SPARK (B0)', 'round3/baseline_spark', 8), ('Ours (--iou-dedupe + push-servo)', 'round3/ours', 8)], 'round 3 held-out'),
    (0, [('Original SPARK (B0)', 'sprint16_official/b0', 0), ('IoU-dedupe only (--iou-dedupe)', 'sprint16_official/iou', 0)], 'sprint16 official'),
]
def meta(run, i):
    return json.load(open(f'{R}/{run}/task0/goal.json'))['perturbations']['task']['task_details'][0]['trial_meta'][i]
def frames(run, s):
    return sorted(glob.glob(f'{R}/{run}/task0/trace/T{s}/*.jpg'))
def cell(run, i, s, method, tag, w=760):
    m = meta(run, i); fr = frames(run, s)
    im = Image.open(fr[-1]).convert('RGB')          # 1280x480: agentview | wrist
    im = im.resize((w, int(im.height * w / im.width)))
    j = m['terminal_state']['joints']
    lines = [(f'{method}', True),
             (f'state {s} ({tag}) - {"SUCCESS" if m["success"] else "FAIL"}', True),
             (f'selected prompts: {m["selected_prompts"]}', False),
             (f'drawer primitive target: "{m["step_events"][0]["label"]}"', False),
             (f'drawer joints (analysis only): top {j["wooden_cabinet_1_top_level"]:+.3f}  '
              f'middle {j["wooden_cabinet_1_middle_level"]:+.3f}  bottom {j["wooden_cabinet_1_bottom_level"]:+.3f}', False),
             (f'final trace frame {fr[-1].split("/")[-1]}  (left: agentview, right: wrist)', False)]
    c = Image.new('RGB', (w, im.height + 26 * len(lines) + 20), 'white'); d = ImageDraw.Draw(c)
    y = 6
    for t, b in lines:
        col = ((200, 30, 30) if 'FAIL' in t else (20, 130, 40)) if t.startswith('state') else (0, 0, 0)
        d.text((8, y), t, font=F(18 if b else 16, b), fill=col); y += 26
    c.paste(im, (0, y + 6)); return c, m, fr
cells = [[cell(run, i, s, meth, tag) for meth, run, i in arms] for s, arms, tag in CASES]
W = 2 * 760 + 40; H = sum(max(c[0].height for c in row) for row in cells) + 90
fig = Image.new('RGB', (W, H), 'white'); d = ImageDraw.Draw(fig)
d.text((10, 10), 'LIBERO-PRO goal task 0: "open the bottom drawer of the cabinet" - final frames of the real evaluation episodes', font=F(20, True), fill=(0, 0, 0))
d.text((10, 40), 'Drawer joint < 0 = pulled open (read from qpos after scoring; analysis only, never seen by the policy).', font=F(16), fill=(60, 60, 60))
y = 80
for row in cells:
    for k, (c, _, _) in enumerate(row):
        fig.paste(c, (10 + k * (760 + 20), y))
    y += max(c[0].height for c in row)
fig.save(f'{OUT}/grounding_outcome.png')
# keyframe strips (5 evenly spaced trace frames, agentview half) + animated webp, per arm
for (s, arms, tag), row in zip(CASES, cells):
    for (meth, run, i), (_, m, fr) in zip(arms, row):
        arm = run.replace('/', '_')
        sel = [fr[round(k * (len(fr) - 1) / 4)] for k in range(5)]
        ims = [Image.open(p).convert('RGB').crop((0, 0, 640, 480)).resize((320, 240)) for p in sel]
        st = Image.new('RGB', (5 * 324, 300), 'white'); dd = ImageDraw.Draw(st)
        dd.text((4, 4), f'{meth} | state {s} | {"SUCCESS" if m["success"] else "FAIL"} | agentview trace frames', font=F(16, True), fill=(0, 0, 0))
        for k, (im, p) in enumerate(zip(ims, sel)):
            st.paste(im, (k * 324, 30)); dd.text((k * 324 + 4, 274), 'frame ' + p.split('/')[-1][:-4], font=F(16), fill=(0, 0, 0))
        st.save(f'{OUT}/keyframes_S{s}_{arm}.png')
        anim = [Image.open(p).convert('RGB').resize((640, 240)) for p in fr[::2]]
        anim[0].save(f'{OUT}/episode_S{s}_{arm}.webp', save_all=True, append_images=anim[1:], duration=80, loop=0, quality=70)
print('done')
