"""Render primary and condition-specific motion-gate scores for official states 30–34."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ARMS = {"stale":"Resume frozen path", "native":"Always monitor", "gated":"Motion-gated monitor"}
CONDITIONS = ("pause", "shift")


def read_scores(folder: Path) -> Counter:
    """Cross-check all 120 terminal results, requiring matched assignments in both conditions."""
    with (folder/"episodes.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    expected = {(arm, condition) for arm in ARMS for condition in CONDITIONS}
    seen = defaultdict(set)
    pairs = defaultdict(set)
    wins = Counter()
    for row in rows:
        key = (row["arm"],row["condition"])
        case = (row["pair"],int(row["state"]))
        if (row["split"] != "confirm" or key not in expected or case in seen[key]
                or row["success"] not in ("True","False")):
            raise ValueError(f"Unexpected confirmation record for {case} {key}")
        seen[key].add(case)
        pairs[case[0]].add(case[1])
        wins[key] += row["success"] == "True"
    if len(pairs) != 4 or any(states != set(range(30,35)) for states in pairs.values()):
        raise ValueError("Expected four object pairs on confirmation states 30–34")
    sample = seen["stale","pause"]
    if len(sample) != 20 or any(seen[key] != sample for key in expected):
        raise ValueError("The figure requires all 120 episodes across the same 20 initial configurations")
    with (folder/"groups.csv").open() as stream:
        aggregate = [r for r in csv.DictReader(stream) if r["pair"] == "ALL"]
    if len(aggregate) != 6 or {(r["arm"],r["condition"]) for r in aggregate} != expected:
        raise ValueError("Missing or duplicate aggregate cells")
    for row in aggregate:
        if ((int(row["assigned"]),int(row["completed"])) != (20,20)
                or wins[row["arm"],row["condition"]] != int(row["successes"])):
            raise ValueError("Episode-level scores and aggregate totals disagree")
    return wins


def plot(scores: Counter, output: Path) -> None:
    """Plot on the same percentage scale to compare conditions with different denominators."""
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"pdf.fonttype":42})
    fig, axes = plt.subplots(1,3,figsize=(9.8,4.25),sharey=True,
                            gridspec_kw={"width_ratios":[1.18,1,1]})
    fig.subplots_adjust(left=.225,right=.965,top=.68,bottom=.24,wspace=.28)
    panels = [("All assignments",40,None),("Pause only",20,"pause"),("Shift during pause",20,"shift")]
    palette = {"stale":"#929ea9","native":"#425d74","gated":"#00786f"}
    for ax, (title, count, condition) in zip(axes,panels):
        for i, (arm, label) in enumerate(ARMS.items()):
            successes = sum(scores[arm,c] for c in CONDITIONS) if condition is None else scores[arm,condition]
            ratio = successes/count
            ax.barh(2-i,ratio,height=.43,color=palette[arm],zorder=2)
            ax.annotate(f"{successes}/{count}", (ratio,2-i), xytext=(4,0),textcoords="offset points",
                        ha="left",va="center",fontsize=10,color="#1e2e37",fontweight="bold",clip_on=False)
        ax.set_xlim(0,1)
        ax.set_xticks((0,.5,1))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
        ax.tick_params(length=0,pad=6,labelsize=9,colors="#435660")
        ax.set_title(title,fontsize=12,loc="left",fontweight="bold",color="#243a47",pad=10)
        ax.set_ylim(-.66,2.57)
        ax.set_axisbelow(True)
        ax.grid(axis="x",linestyle="--",color="#dde2e5",linewidth=.8)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_yticks((2,1,0),list(ARMS.values()))
    axes[0].tick_params(axis="y",labelsize=11,colors="#263a44",pad=9)
    fig.text(.035,.93,"When should SPARK recheck the scene?",fontsize=19,fontweight="bold",color="#192e39",va="top")
    fig.text(.036,.805,"Terminal task success on four object pairs, each tested from five new starting states.",
             color="#40545e",fontsize=11)
    fig.text(.035,.045,"Each of the 20 starting configurations appears in both conditions. All assigned episodes count.",
             color="#435660",fontsize=9.5)
    output.mkdir(parents=True,exist_ok=True)
    fig.savefig(output/"terminal-success.png",dpi=220,facecolor="white")
    fig.savefig(output/"terminal-success.pdf",facecolor="white",metadata={"Title":"Motion-gate follow-up · terminal task success"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm",type=Path,default=Path("results/moving-destination/motion-gate/confirm"))
    parser.add_argument("--output",type=Path,default=Path("results/moving-destination/motion-gate/media"))
    args = parser.parse_args()
    plot(read_scores(args.confirm),args.output)
