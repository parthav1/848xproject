"""Side-by-side videos (left: B0, right: arm) from the trace frames of the same trial. Usage: make_videos.py <task> <arm> <trial_dir_name> <out.mp4>"""
import sys, os, glob, cv2, numpy as np
task, arm, tdir, out = sys.argv[1:5]
root = 'results/round2/final'
def frames(a):
    return sorted(glob.glob(f'{root}/{a}/task{task}/trace/{tdir}/*.jpg'))
fa, fb = frames('b0'), frames(arm)
n = max(len(fa), len(fb))
def get(fs, i, label):
    img = cv2.imread(fs[min(i, len(fs) - 1)])
    img = img[:, :img.shape[1] // 2]          # agentview half of the 2-view jpg
    cv2.putText(img, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img
h, w = get(fa, 0, 'x').shape[:2]
vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'), 15, (2 * w, h))
for i in range(n):
    vw.write(np.hstack([get(fa, i, 'B0'), get(fb, i, arm)]))
vw.release(); print(out, n, 'frames')
