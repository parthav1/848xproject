"""Draw the outcome for every paired moving-button trial from the audited CSV."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.csv.open() as stream:
        rows = list(csv.DictReader(stream))
    models = list(dict.fromkeys(r["model"] for r in rows))
    figure, axes = plt.subplots(len(models), 1, figsize=(8.2, 6.8), squeeze=False)
    figure.subplots_adjust(left=.27, right=.89, bottom=.13, top=.84, hspace=.85)
    colors = ["#dedede", "#f1e6ce", "#207c73"]
    cells = [("pause", "resume"), ("pause", "refresh"), ("shift", "resume"), ("shift", "refresh")]
    for model, ax in zip(models, axes.flat):
        panel = [r for r in rows if r["model"] == model]
        seeds = sorted({int(r["seed"]) for r in panel})
        data = []
        for condition, policy in cells:
            cell = {int(r["seed"]): r for r in panel if (r["condition"], r["policy"]) == (condition, policy)}
            data.append([1+int(cell[s]["final_success"]) if cell[s]["status"] == "completed" else 0 for s in seeds])
        ax.imshow(data, vmin=0, vmax=2, cmap=ListedColormap(colors), aspect="auto")
        for i, row in enumerate(data):
            for j, code in enumerate(row):
                ax.text(j, i, ["ERR", "–", "✓"][code], ha="center", va="center",
                        color="white" if code == 2 else "#403927", fontsize=13)
            ax.text(len(seeds)-.38, i, f"{row.count(2)}/{len(seeds)}", va="center", color="#243e45")
        ax.set_xticks(range(len(seeds)), labels=[f"Seed {s}" for s in seeds])
        ax.set_yticks(range(4), labels=["Pause · resume", "Pause · refresh", "Move target · resume", "Move target · refresh"])
        ax.set_title(model.split("/")[-1], loc="left", fontsize=13, weight="bold")
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    figure.text(.045, .955, "Does the robot press the button after a stop?", fontsize=17, weight="bold")
    figure.text(.045, .905, "RLBench PushButton  ·  12 cm target displacement  ·  one frozen program per model", fontsize=10)
    figure.text(.045, .035, "✓  Task successful at program end       –  Task unsuccessful       ERR  Execution error", fontsize=10)
    figure.savefig(args.output, dpi=190, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
