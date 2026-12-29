"""Dataset inspection figure for the report: camera frames + state/action curves of one episode.

Same content the LeRobot dataset visualizer shows (both camera streams and the per-frame
observation.state / action plots), rendered to a static image for the PDF.

Usage: python report/plot_episode.py datasets/tung/cup_v1 <episode_index> <out.png>
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
# Sequential blue ramp for the 7 arm joints (an ordered set, not identities).
JOINTS = ["#9dc8f7", "#6aabf1", "#338ced", "#257de0", "#2370cd", "#1757ac", "#0e3d7e"]
GRIP = "#f47230"


def main(root, ep, out):
    ds = LeRobotDataset(root.rstrip("/").split("datasets/")[-1], root=root, episodes=[ep],
                        video_backend="pyav")
    n = ds.num_frames
    picks = [0, n // 3, 2 * n // 3, n - 1]
    fps = ds.fps
    state = np.stack([ds.hf_dataset[i]["observation.state"].numpy() for i in range(n)])
    action = np.stack([ds.hf_dataset[i]["action"].numpy() for i in range(n)])
    t = np.arange(n) / fps

    fig = plt.figure(figsize=(8.0, 5.6), dpi=170)
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.25], hspace=0.28, wspace=0.05)
    for col, i in enumerate(picks):
        item = ds[i]
        for row, cam in enumerate(["front", "wrist"]):
            ax = fig.add_subplot(gs[row, col])
            img = item[f"observation.images.{cam}"].permute(1, 2, 0).numpy()
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(GRID)
            if row == 0:
                ax.set_title(f"t = {i / fps:.1f} s", fontsize=8, color=INK)
            if col == 0:
                ax.set_ylabel(cam, fontsize=8, color=INK2)

    ax = fig.add_subplot(gs[2, :2])
    for j in range(7):
        ax.plot(t, state[:, j], color=JOINTS[j], lw=1.2)
    ax.set_title("observation.state: joints 1-7 (rad)", fontsize=8, color=INK, loc="left")
    ax2 = fig.add_subplot(gs[2, 2:])
    ax2.plot(t, state[:, 7], color=JOINTS[3], lw=1.4, label="finger position (m)")
    # Command drawn on the finger axis: high = open (>= 0), zero = close (< 0).
    cmd = (action[:, 7] >= 0).astype(float) * state[:, 7].max()
    ax2.plot(t, cmd, color=GRIP, lw=1.2, ls="--", label="gripper command (open / close)")
    ax2.set_title("gripper", fontsize=8, color=INK, loc="left")
    ax2.legend(fontsize=7, frameon=False, loc="lower left")
    for a in (ax, ax2):
        a.set_xlabel("time (s)", fontsize=8, color=INK2)
        a.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
        a.tick_params(colors=INK2, labelsize=7)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(GRID)
    task = ds.meta.tasks.index[int(ds.hf_dataset[0]["task_index"])] if hasattr(ds.meta.tasks, "index") else ""
    fig.suptitle(f"{root.split('/')[-1]}, episode {ep} ({n} frames at {fps} fps): \"{task}\"",
                 fontsize=9, color=INK, x=0.06, ha="left")
    fig.savefig(out, bbox_inches="tight")
    print(out, n)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
