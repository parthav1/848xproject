"""Plot terminal task success from the complete moving-destination confirmation experiment."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


METHODS = {
    "stale": "Resume frozen path",
    "native": "SPARK scene monitor",
    "track": "RGB-D template tracking",
    "sol": "GPT-6.2 Sol · local waypoint",
    "astra": "GPT-6.2 Astra · local waypoint",
    "full": "GPT-6.2 Sol · full behavior tree",
}
CONDITIONS = {"pause": "Pause only", "shift": "Shift destination during pause"}
DENOMINATOR = 20


def confirmed_scores(folder: Path) -> dict[tuple[str, str], int]:
    """Require one outcome per assigned method, condition and reset, and verify aggregate totals."""
    with (folder / "episodes.csv").open() as stream:
        episodes = list(csv.DictReader(stream))
    expected = {(method, cond) for method in METHODS for cond in CONDITIONS}
    keys: set[tuple[str, str, str]] = set()
    cases = defaultdict(set)
    scores = Counter()
    for row in episodes:
        method, cond, case = row["arm"], row["condition"], row["case"]
        key = method, cond, case
        if row.get("split") != "confirm" or (method, cond) not in expected or key in keys:
            raise ValueError(f"Unexpected or duplicate confirmation row {key}")
        if row["success"] not in ("True", "False"):
            raise ValueError(f"Invalid terminal success value at {key}")
        keys.add(key)
        cases[method, cond].add(case)
        scores[method, cond] += row["success"] == "True"
    sample = cases["stale", "pause"]
    if len(sample) != DENOMINATOR or any(cases[key] != sample for key in expected):
        raise ValueError("The figure requires all 240 confirmation episodes on the same 20 cases")
    with (folder / "groups.csv").open() as stream:
        groups = [r for r in csv.DictReader(stream) if r["pair"] == "ALL"]
    seen = set()
    for row in groups:
        key = row["arm"], row["condition"]
        if key not in expected or key in seen or int(row["assigned"]) != DENOMINATOR:
            raise ValueError("Unexpected aggregate row")
        if int(row["completed"]) != DENOMINATOR or int(row["successes"]) != scores[key]:
            raise ValueError(f"Episode and aggregate scores disagree at {key}")
        seen.add(key)
    if seen != expected:
        raise ValueError("Missing aggregate results")
    return dict(scores)


def make_figure(scores: dict[tuple[str, str], int], output: Path) -> None:
    """Draw both conditions on a shared 0–20 axis and label their counts directly."""
    colors = {"pause": "#455c79", "shift": "#00796e"}
    markers = {"pause": "o", "shift": "D"}
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "pdf.fonttype":42})
    fig, ax = plt.subplots(figsize=(9.25, 5.3), layout=None)
    fig.subplots_adjust(left=.345, right=.95, top=.77, bottom=.17)
    for i, method in enumerate(METHODS):
        y = len(METHODS) - 1 - i
        center = .11
        positions = [(scores[method, "pause"], y+center), (scores[method, "shift"], y-center)]
        ax.plot(*zip(*positions), linewidth=1.5, color="#bdc8cb", zorder=1)
        for (x, yi), cond in zip(positions, CONDITIONS):
            ax.scatter(x, yi, s=72 if cond=="pause" else 56, color=colors[cond], marker=markers[cond],
                       facecolors="white" if cond=="pause" else colors[cond], linewidth=1.8,
                       zorder=3, clip_on=False)
            # Put each label outside the connector; offset ties in opposite directions.
            other = positions[1 if cond == "pause" else 0][0]
            right = x > other if x != other else cond == "shift"
            if x == 0: right = True
            if x == DENOMINATOR: right = False
            ax.annotate(str(x), (x, yi),
                        xytext=(8 if right else -8, 3 if cond=="pause" else -3),
                        textcoords="offset points", ha="left" if right else "right", va="center",
                        color=colors[cond], fontsize=11, fontweight="bold")
    ax.set_yticks(range(len(METHODS)), labels=list(METHODS.values())[::-1])
    ax.set_ylim(-.55, len(METHODS)-.45)
    ax.set_xlim(0, DENOMINATOR)
    ax.set_xticks(range(0, DENOMINATOR+1, 5))
    ax.set_xlabel("Completed tasks out of 20", labelpad=10)
    ax.grid(axis="x", color="#dfe5e6", linestyle="--", linewidth=.8)
    ax.tick_params(axis="both", length=0, pad=8, colors="#23323d")
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_axisbelow(True)
    fig.text(.033,.955,"Placing an object after an interruption", fontsize=19, fontweight="bold", color="#1c2c36", va="top")
    fig.text(.035,.885,"Terminal task success on four object pairs and five starting states per pair.",
             color="#40545e", fontsize=11)
    handles = [Line2D([],[], color=colors[k], marker=markers[k], markeredgewidth=1.6,
                      markerfacecolor="white" if k=="pause" else colors[k], linestyle="None", markersize=7)
               for k in CONDITIONS]
    fig.legend(handles,list(CONDITIONS.values()), loc="upper left", bbox_to_anchor=(.025,.86), ncol=2,
               frameon=False, handletextpad=.35, columnspacing=2)
    fig.text(.035,.025,"Each method received the same 20 assigned cases, including failures before the interruption.",
             fontsize=9, color="#53656c")
    output.mkdir(parents=True,exist_ok=True)
    fig.savefig(output/"terminal-success.png", dpi=220, facecolor="white")
    fig.savefig(output/"terminal-success.pdf", facecolor="white", metadata={"Title":"Moving destination · terminal success"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", type=Path, default=Path("results/moving-destination/confirm"))
    parser.add_argument("--output", type=Path, default=Path("results/moving-destination/media"))
    opts = parser.parse_args()
    make_figure(confirmed_scores(opts.confirm), opts.output)
