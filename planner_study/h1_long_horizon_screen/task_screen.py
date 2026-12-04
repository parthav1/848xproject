# Screens E1 v2 (B0, unperturbed, run-to-end) results for a multi-stage task candidate.
import json, glob, collections
R = "/fs/gamma-projects/FFD3D/Junhui/vox_research/runs"
out = {}
for f in sorted(glob.glob(f"{R}/20261126_e1v2_*/*/result.json")):
    d = json.load(open(f)); ep = f.split("/")[-2]; t = ep.split("_seed")[0]
    out.setdefault(t, []).append(dict(episode=ep, final_success=d.get("final_success"), outcome=d.get("outcome"),
        first_success_subtask=d.get("first_success_subtask"), subtasks=[s["query"] for s in d.get("subtasks") or []], source=f))
json.dump(out, open("task_screen.json", "w"), indent=1)
for t, eps in out.items():
    c = collections.Counter(len(e["subtasks"]) for e in eps)
    print(f"{t:32s} n={len(eps)} success@end={sum(bool(e['final_success']) for e in eps)} subtasks_executed={dict(sorted(c.items()))}")
