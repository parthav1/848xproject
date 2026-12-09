"""Project the LIBERO task-5 goal and terminal carton XY onto the recorded external views.

From the project root, source .cache/spark-env.sh, then run this script in the
simulator environment. It uses only the scene geometry and saved job outputs.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
from PIL import Image
from robosuite.utils.camera_utils import get_camera_transform_matrix

from spark_bench.fair.config import FairConfig
from spark_bench.fair.env import ProSuite, make_env


def load_geometry(state: int, height: int, width: int) -> tuple:
    suite = ProSuite("libero_goal", "libero_goal_task")
    env = make_env(suite.get_task_bddl_file_path(5), FairConfig())
    try:
        env.seed(state)
        env.reset()
        env.set_init_state(suite.get_task_init_states(5)[state])
        sim = env.sim
        site = sim.model.site_name2id("main_table_stove_front_region")
        np.testing.assert_allclose(sim.data.site_xmat[site].reshape(3, 3), np.eye(3))
        center = sim.data.site_xpos[site].copy()
        radii = sim.model.site_size[site, :2].copy()
        camera = get_camera_transform_matrix(sim, "agentview", height, width)
        return center, radii, camera
    finally:
        env.close()


def project(points: np.ndarray, camera: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack((points, np.ones(len(points))))
    uvz = homogeneous @ camera[:3].T
    return uvz[:, :2] / uvz[:, 2:3]


def main(run: Path, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 5))
    fig.subplots_adjust(left=.018, right=.982, top=.78, bottom=.12, wspace=.022)
    fig.text(.02, .942, "Where did the cream cheese finish?", fontsize=19, weight="bold")
    fig.text(.02, .88, "Green outline = 8 × 8 cm scoring region on the table     •     Pink dot = carton center projected onto the table", fontsize=11)
    geometry = None
    for ax, arm, label in zip(axes, ("stock", "adapted"), ("Original SPARK", "Modified SPARK")):
        base = run / arm
        details = json.loads((base / "goal.json").read_text())["perturbations"]["task"]["task_details"][0]
        assert details["task_id"] == 5 and details["trial_offset"] == 0
        trial = details["trial_meta"][0]
        point = np.array(trial["terminal_state"]["bodies"]["cream_cheese_1_main"])
        frames = sorted((base / "trace/T0").glob("*.jpg"))
        with Image.open(frames[-1]) as pair:
            w, h = pair.width // 2, pair.height
            frame = pair.crop((0, 0, w, h))
        if geometry is None:
            geometry = load_geometry(0, h, w)
        center, radii, camera = geometry
        xy = center[:2] + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * radii
        corners = project(np.column_stack((xy, np.full(4, center[2]))), camera)
        footprint = project(np.array([[*point[:2], center[2]]]), camera)[0]
        gaps = np.abs(point[:2] - center[:2]) - radii
        inside = bool(np.max(gaps) < 0)
        assert inside == trial["success"]
        edge_cm = 100 * (-np.max(gaps) if inside else np.linalg.norm(np.maximum(gaps, 0)))
        ax.imshow(frame)
        ax.add_patch(Polygon(corners, closed=True, facecolor="none", edgecolor="#17372b", linewidth=4.5))
        ax.add_patch(Polygon(corners, closed=True, facecolor="none", edgecolor="#69f3af", linewidth=2.5))
        ax.scatter(*footprint, s=57, c="#db1967", edgecolors="white", linewidths=1.3, zorder=3)
        ax.set_xlim(220, 565)
        ax.set_ylim(365, 138)
        ax.set_axis_off()
        ax.set_title(f"{label}   ·   {'Passed' if inside else 'Failed'}", loc="left", fontsize=13, weight="bold")
        loc = "inside the nearest edge" if inside else "outside the region"
        ax.text(.018, .032, f"{edge_cm:.1f} cm {loc}", transform=ax.transAxes,
                color="white", fontsize=10, bbox=dict(facecolor="#182b32", edgecolor="none", pad=4))
    fig.text(.02, .062, "LIBERO-PRO Goal task 5, state 0. Same external camera and crop. Overlays added after scoring.", fontsize=10)
    fig.savefig(output, dpi=165, facecolor="white", bbox_inches="tight", pad_inches=.14)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.run, args.output)
