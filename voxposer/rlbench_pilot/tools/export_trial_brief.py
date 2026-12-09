"""Create a one-page project handout from the audited results and camera captures."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/dec01"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clutter_run", type=Path, help="Full-task Slurm output containing trial-0 and trial-4")
    args = parser.parse_args()
    table = json.loads((REPORT / "clutter-summary.json").read_text())
    native = list(csv.DictReader((REPORT / "native-distractors.csv").open()))
    with (REPORT / "costs.json").open() as stream:
        cost = json.load(stream)["metered_usd"]
    fig = plt.figure(figsize=(8.5, 11), facecolor="white")
    def txt(x, y, s, size, weight="normal", color="#172c3a"):
        fig.text(x, y, s, va="top", ha="left", fontsize=size, weight=weight, color=color)
    txt(.065,.957,"VoxPoser in clutter and after a stop",22,"bold")
    txt(.065,.912,"Panda manipulation in RLBench   ·   December 2026",11,color="#465d66")
    txt(.065,.864,"A successful button press can still involve an arm collision.",14,"bold")
    for i, (filename, caption) in enumerate([
        ("trial-0/clutter-initial.png", "Uncluttered PushButton scene"),
        ("trial-4/clutter-contact.png", "Four obstacles · first contact on link 5"),
    ]):
        ax = fig.add_axes([.065 + .455*i, .63, .415, .201])
        ax.imshow(Image.open(args.clutter_run / filename))
        ax.axis("off")
        txt(.065 + .455*i, .626, caption, 10)
    txt(.065,.586,"Full task in four-obstacle layouts",14,"bold")
    txt(.065,.557,"Same recorded Qwen program and five matched layouts per condition.",10)
    labels = {"original":"Original VoxPoser", "off-the-shelf":"Collision-aware PyRep",
              "shift-resume":"Moved button · resume", "shift-refresh":"Moved button · refresh"}
    entries = [r for r in table if r["count"] == 4]
    ax = fig.add_axes([.065,.353,.87,.174])
    ax.axis("off")
    data = [[labels[r["method"]],f'{r["final_success"]}/5',f'{r["collision_free_success"]}/5',
             f'{r["arm_contact"]}/5'] for r in entries]
    grid = ax.table(cellText=data,colLabels=["Controller","Button pressed","Contact-free press","Arm contact"],
                    colWidths=[.32,.22,.25,.21],cellLoc="center",bbox=[0,0,1,1])
    grid.auto_set_font_size(False)
    grid.set_fontsize(10)
    for (i,j), cell in grid.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#204957" if i==0 else ("#e3efec" if i%2 else "#f0f4f4"))
        cell.get_text().set_color("white" if i==0 else "#172c3a")
        if j == 0:
            cell.get_text().set_ha("left")
    txt(.065,.322,"Recovery when the scene changes",14,"bold")
    txt(.065,.294,"With no added clutter, a 12 cm shift caused both frozen programs to miss in all six\n"
        "seeds. Refreshing the target map recovered 4/6 for Qwen and 6/6 for GPT. In six\n"
        "separate link-obstructed reaches, resuming gave 0/6 collision-free completions,\n"
        "PyRep gave 6/6, and our whole-arm value-map planner gave 5/6.",10.5)
    txt(.065,.197,"Fresh code generation on a stock task",14,"bold")
    scores = [sum(int(r["final_success"]) for r in native if r["model"].startswith(m)) for m in ("Qwen","gpt")]
    txt(.065,.168,f"PutRubbishInBin includes two tomato distractors. Qwen2.5-Coder-14B completed\n"
        f"{scores[0]}/3 trials and GPT-6.2 Sol completed {scores[1]}/3. Total estimated OpenAI spend across\n"
        f"all project tests and diagnostics was ${cost:.2f}.",10.5)
    txt(.065,.082,"Pilot scope",10,"bold")
    txt(.065,.061,"The link-blocking scenes were constructed deliberately. Counts describe these layouts\n"
        "and seeds. The tested recovery policies receive an explicit interruption signal.",9,color="#465d66")
    fig.savefig(REPORT / "experiment-brief.pdf", metadata={"Title":"VoxPoser in clutter and after a stop"})
    plt.close(fig)


if __name__ == "__main__":
    main()
