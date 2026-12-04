"""Offline memory eval. Policy-side inputs: mask + point cloud only. GT used only for metrics."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from planning.memory import STCMMemory
d = np.load("raw/frames.npz"); g = json.load(open("raw/gt_log.json"))
H = {"blue cube": 81, "green cube": 90, "red cube": 91, "box": 113}; MIN_PX = 1; T = d["mask"].shape[0]
def perceive(t):  # visibility-restricted perception
    m, pc = d["mask"][t], d["pc"][t]; objs = []
    for lab, h in H.items():
        sel = m == h
        if sel.sum() >= MIN_PX:
            p = pc[sel]; objs.append({"id": h, "label": lab, "centroid": p.mean(0), "size": p.max(0) - p.min(0), "npx": int(sel.sum())})
    return objs
mem = STCMMemory(); last = {}
rows = []
for t in range(T):
    objs = perceive(t); mem.update(t, objs)
    vis = {o["label"]: o for o in objs}
    for lab in H:
        gt = np.array(g["gt"][t][lab])
        a = vis[lab]["centroid"] if lab in vis else None                      # (a) current obs only
        # (b) original STCM: what it exposes for this object = its entry in the current history frame
        b_entry = [o for o in mem.history[-1] if o["label"] == lab]
        b = b_entry[0]["centroid"] if b_entry else None
        # (c) last-seen memory: most recent STCM history entry with this id + radius (object extent)
        c = None; rad = None; age = None
        for k in range(len(mem.history) - 1, -1, -1):
            e = [o for o in mem.history[k] if o["id"] == H[lab]]
            if e: c = e[0]["centroid"]; rad = float(np.linalg.norm(e[0]["size"]) / 2); age = t - k; cid = e[0]["id"]; break
        err = lambda x: None if x is None else float(np.linalg.norm(np.asarray(x) - gt))
        rows.append({"t": t, "label": lab, "npx": int(vis[lab]["npx"]) if lab in vis else 0, "gt": gt.tolist(),
                     "a": None if a is None else np.asarray(a).tolist(), "b": None if b is None else np.asarray(b).tolist(),
                     "c": None if c is None else np.asarray(c).tolist(), "c_radius": rad, "c_age": age,
                     "err_a": err(a), "err_b": err(b), "err_c": err(c), "c_id": cid if c is not None else None})
json.dump(rows, open("raw/per_frame.json", "w")); json.dump(mem.event_log, open("raw/stcm_event_log.json", "w"), indent=1, default=str)
# metrics recomputed from per_frame.json
R = [r for r in rows if r["label"] == "red cube"]
occ = [r for r in R if r["npx"] == 0]; occ_t = [r["t"] for r in occ]
part = [r for r in R if 0 < r["npx"] < 64]
reapp = [r for r in R if r["npx"] > 0 and r["t"] > max(occ_t)][:5]
full = [r for r in R if r["npx"] >= 64]
def summ(rs, k):
    e = [r["err_" + k] for r in rs if r["err_" + k] is not None]
    return {"availability": len(e) / max(len(rs), 1), "mean_err_cm": None if not e else 100 * float(np.mean(e)), "max_err_cm": None if not e else 100 * float(np.max(e))}
met = {"occluded_frames": [min(occ_t), max(occ_t), len(occ_t)],
       "occluded": {k: summ(occ, k) for k in "abc"}, "partially_visible": {k: summ(part, k) for k in "abc"},
       "after_reappearance_5f": {k: summ(reapp, k) for k in "abc"}, "fully_visible": {k: summ(full, k) for k in "abc"},
       "c_within_radius_occluded": float(np.mean([r["err_c"] <= r["c_radius"] for r in occ])),
       "c_radius_m": occ[0]["c_radius"], "c_max_age_frames": max(r["c_age"] for r in occ),
       "identity_consistent_c": all(r["c_id"] == 91 for r in R if r["c_id"] is not None),
       "stcm_events_red": [e for e in mem.event_log if "red cube" in e.get("description", "") and e["type"] in ("DISAPPEAR", "APPEAR", "MOVE")]}
json.dump(met, open("raw/metrics.json", "w"), indent=1, default=str); print(json.dumps(met, indent=1, default=str))
# plot
ts = [r["t"] for r in R]; fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
for i, (k, name, mk) in enumerate([("a", "(a) current obs", "o"), ("b", "(b) STCM (orig)", "x"), ("c", "(c) last-seen mem", ".")]):
    ax[0].plot([r["t"] for r in R if r[k]], [r[k][2] for r in R if r[k]], mk, label=name, ms=4 + 2 * (2 - i))
    ax[1].plot([r["t"] for r in R if r["err_" + k] is not None], [100 * r["err_" + k] for r in R if r["err_" + k] is not None], mk, label=name)
ax[0].plot(ts, [r["gt"][2] for r in R], "k-", label="GT (eval only)"); ax[0].set_ylabel("red cube z (m)")
for a_ in ax: a_.axvspan(min(occ_t) - .5, max(occ_t) + .5, color="grey", alpha=.25)
ax[1].set_ylabel("error vs GT (cm)"); ax[1].set_xlabel("frame (grey = fully occluded by box)"); ax[0].legend(fontsize=7); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig("media/red_cube_memory_vs_gt.png", dpi=120)
# media
key = [5, 24, 27, 35, 51, 75]; fig, ax = plt.subplots(3, len(key), figsize=(2.2 * len(key), 6.6))
for j, t in enumerate(key):
    ax[0, j].imshow(d["rgb"][t]); ax[0, j].set_title(f"t={t} redpx={R[t]['npx']}", fontsize=8)
    ax[1, j].imshow(d["depth"][t], cmap="viridis"); m = d["mask"][t]
    vis = np.zeros(m.shape + (3,)); vis[m == 81] = [0, 0, 1]; vis[m == 90] = [0, 1, 0]; vis[m == 91] = [1, 0, 0]; vis[m == 113] = [.8, .6, .2]
    ax[2, j].imshow(vis)
for a_ in ax.ravel(): a_.axis("off")
plt.tight_layout(); plt.savefig("media/rgb_depth_vismask_keyframes.png", dpi=120)
from PIL import Image; fr = [Image.fromarray(x).resize((256, 256), Image.NEAREST) for x in d["rgb"]]; fr[0].save("media/front_rgb_sequence.gif", save_all=True, append_images=fr[1:], duration=100, loop=0)
json.dump({"media/rgb_depth_vismask_keyframes.png": {"scene": "RLBench cover_bottom_block_with_box (sprint-3 task), default reset, front cam 128x128", "frames": key, "rows": "RGB / depth / visibility mask (blue,green,red cubes, box)", "arm": "perception input (all arms)", "source": "raw/frames.npz, real CoppeliaSim render"},
           "media/front_rgb_sequence.gif": {"scene": "same", "frames": [0, T - 1], "arm": "input", "source": "raw/frames.npz"},
           "media/red_cube_memory_vs_gt.png": {"scene": "same", "frames": [0, T - 1], "arm": "a,b,c vs GT", "source": "raw/per_frame.json"}},
          open("media/manifest.json", "w"), indent=1)
