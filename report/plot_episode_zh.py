"""附錄 D 示範資料範例（中文）：兩台相機的影像，以及關節狀態、夾爪位置與夾爪指令的時間序列。

用法：.venv/bin/python report/plot_episode_zh.py datasets/tung/cup_v1 0 report/figures/zh/dataset_v1_ep0.png
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from lerobot.datasets.lerobot_dataset import LeRobotDataset

for fam in ("Noto Sans CJK TC", "Noto Sans CJK JP"):
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
plt.rcParams["axes.unicode_minus"] = False
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
JOINTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e44ad", "#e24d8b", "#5d6d7e"]
GRIP = "#f47230"


def style(a):
    a.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
    a.tick_params(colors=INK2, labelsize=8)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color(GRID)


def main(root, ep, out, label=None):
    ds = LeRobotDataset(root.rstrip("/").split("datasets/")[-1], root=root, episodes=[ep], video_backend="pyav")
    n, fps = ds.num_frames, ds.fps
    state = np.stack([ds.hf_dataset[i]["observation.state"].numpy() for i in range(n)])
    action = np.stack([ds.hf_dataset[i]["action"].numpy() for i in range(n)])
    t = np.arange(n) / fps
    closed = action[:, 7] < 0
    grasp = int(np.argmax(closed)); release = grasp + int(np.argmax(~closed[grasp:]))
    picks = [0, grasp, (grasp + release) // 2, release]
    names = ["開始", "夾爪開始閉合（夾取）", "搬運中", "夾爪開始打開（釋放）"]

    fig = plt.figure(figsize=(10, 7.4), dpi=170)
    gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1.1, 0.7], hspace=0.45, wspace=0.06)
    for col, (i, nm) in enumerate(zip(picks, names)):
        item = ds[i]
        for row, (cam, cn) in enumerate([("front", "正面相機"), ("wrist", "腕部相機")]):
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(item[f"observation.images.{cam}"].permute(1, 2, 0).numpy())
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(GRID)
            if row == 0:
                ax.set_title(f"({'abcd'[col]}) t = {i / fps:.2f} 秒\n{nm}", fontsize=8.5, color=INK)
            if col == 0:
                ax.set_ylabel(cn, fontsize=9, color=INK2)
    ax = fig.add_subplot(gs[2, :2])
    for j in range(7):
        ax.plot(t, state[:, j], color=JOINTS[j], lw=1.2, label=f"關節 {j + 1}")
    ax.set_title("關節角度（observation.state 前 7 維，rad）", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=7, frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, -0.62))
    ax2 = fig.add_subplot(gs[2, 2:])
    ax2.plot(t, state[:, 7] * 100, color=JOINTS[0], lw=1.4)
    ax2.set_title("單側夾爪手指位置（observation.state 第 8 維，cm）", fontsize=9, color=INK, loc="left")
    ax3 = fig.add_subplot(gs[3, 2:], sharex=ax2)
    ax3.step(t, (~closed).astype(float), color=GRIP, lw=1.3, where="post")
    ax3.set_yticks([0, 1]); ax3.set_yticklabels(["閉合", "打開"])
    ax3.set_title("夾爪指令（action 第 8 維，依正負號）", fontsize=9, color=INK, loc="left")
    ax3.set_xlabel("時間（秒）", fontsize=9, color=INK2)
    for a in (ax, ax2, ax3):
        style(a)
        for i in picks:
            a.axvline(i / fps, color=INK2, lw=0.8, ls="--")
    ax.set_xlabel("時間（秒）", fontsize=9, color=INK2)
    fig.suptitle(f"{label or root.rstrip('/').split('/')[-1]} 第 {ep} 筆示範（{n} 幀，{fps} fps）；虛線為上方影像的取樣時刻",
                 fontsize=10, color=INK, x=0.06, ha="left")
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print(out, n, picks)


if __name__ == "__main__":
    # optional 4th argument: dataset label shown in the title (default: the folder name)
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
