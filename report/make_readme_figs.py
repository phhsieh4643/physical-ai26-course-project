"""Figures for README_zh.md: dataset distributions, success rates, and eval runs over the training data.

Usage (from the repo root): PYTHONPATH=report .venv/bin/python report/make_readme_figs.py
Writes report/figures/zh/*.png.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Rectangle

from distribution_tables import first_frames
from fixed_split import LIGHT, LIGHT_MIN, LIGHT_N, POSE, POSE_MIN, POSE_N, light_cell, pose_cell

# Chinese labels need a CJK font.
for fam in ("Noto Sans CJK TC", "Noto Sans Mono CJK TC", "Noto Serif CJK TC"):
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
plt.rcParams["axes.unicode_minus"] = False

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE_CUP, PINK_CUP, LIGHT_PT = "#257de0", "#e24d8b", "#666666"
GOOD, BAD = "#0aac23", "#dc3c3d"          # status colors, always paired with marker shape
COVER = "#d8f0dc"                          # cell that meets the spec minimum
OUT = Path("report/figures/zh")

DATASETS = [("v1", "cup_v1"), ("v2", "cup_v2"), ("v3", "cup_v3"), ("final", "cup_final")]
MODELS = [  # label, training dataset, rollout log
    ("E1：用 v1 訓練", "cup_v1", "20261215-155055"),
    ("E2：用 v2 訓練", "cup_v2", "20261215-172021"),
    ("E3：用 v3 訓練", "cup_v3", "20261215-191619"),
    ("E4：v2 + 影像增強", "cup_v2", "20261216-003608"),
    ("Final：用 final 訓練（6 萬步）", "cup_final", "20261216-090251"),
]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=7)


def grid(ax, xr, yr, n, counts=None, minimum=None):
    xe, ye = np.linspace(*xr, n + 1), np.linspace(*yr, n + 1)
    for i in range(n):
        for j in range(n):
            ok = counts is not None and counts.get((i, j), 0) >= minimum
            ax.add_patch(Rectangle((xe[i], ye[j]), xe[i + 1] - xe[i], ye[j + 1] - ye[j],
                                   facecolor=COVER if ok else "none", edgecolor="#bbbbbb", lw=0.6, zorder=0))
    ax.add_patch(Rectangle((xr[0], yr[0]), xr[1] - xr[0], yr[1] - yr[0], fill=False,
                           edgecolor=INK, lw=1.0, zorder=3))


def load(name):
    ff = first_frames(f"datasets/tung/{name}")
    d = {o: np.stack(ff[f"object_position.{o}"].to_numpy())[:, :2] for o in POSE}
    d["light"] = np.stack(ff["lighting.rect_light"].to_numpy())
    return d


def counts(d, key):
    c = {}
    for p in d[key]:
        k = light_cell(p) if key == "light" else pose_cell(key, p)
        if k is not None:
            c[k] = c.get(k, 0) + 1
    return c


def lim(r, pad):
    return r[0] - pad, r[1] + pad


def fig_distribution(data):
    fig, axes = plt.subplots(len(DATASETS), 3, figsize=(10, 12.2), dpi=150)
    heads = ["藍杯的起始位置", "粉杯的起始位置", "燈光（強度 × 色溫）"]
    for r, (tag, name) in enumerate(DATASETS):
        d = data[name]
        for c, key in enumerate(("blue_cup", "pink_cup", "light")):
            ax = axes[r, c]
            if key == "light":
                (xr, yr), n, m, col = LIGHT, LIGHT_N, LIGHT_MIN, LIGHT_PT
                pts = d["light"]
                ax.set_xlim(*lim(xr, 400)); ax.set_ylim(*lim(yr, 250))
            else:
                (xr, yr), n, m = POSE[key], POSE_N, POSE_MIN
                col = BLUE_CUP if key == "blue_cup" else PINK_CUP
                pts = d[key]
                ax.set_xlim(*lim(xr, 0.015)); ax.set_ylim(*lim(yr, 0.015)); ax.set_aspect("equal")
            cnt = counts(d, key)
            grid(ax, xr, yr, n, cnt, m)
            ax.scatter(pts[:, 0], pts[:, 1], s=5, color=col, alpha=0.55, lw=0, zorder=2)
            ok = sum(1 for v in cnt.values() if v >= m)
            ax.set_title(f"{tag}（{len(pts)} 集）｜達標格 {ok}/{n * n}", fontsize=9, color=INK, loc="left")
            if r == 0:
                ax.text(0, 1.22, heads[c], transform=ax.transAxes, fontsize=11, color=INK, weight="bold")
            if r == len(DATASETS) - 1:
                ax.set_xlabel("強度" if key == "light" else "x（公尺）", fontsize=8, color=INK2)
            ax.set_ylabel("色溫（K）" if key == "light" else "y（公尺）", fontsize=8, color=INK2)
            style(ax)
    fig.text(0.01, 0.005, "黑框 = 公開 eval 的隨機範圍；格線 = 驗證規格的格子；淺綠格 = 這一格的示範數量達標"
             "（位置每格 ≥ 3 集、燈光每格 ≥ 5 集）；每個點 = 一集示範的起始狀態。", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    fig.savefig(OUT / "dataset_distribution.png")
    plt.close(fig)


def fig_success_bar(results):
    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=150)
    labels = [m[0].replace("：", "\n") for m in MODELS]
    vals = [results[m[2]][0] for m in MODELS]
    x = np.arange(len(vals))
    ax.bar(x, vals, width=0.55, color=BLUE_CUP, zorder=2)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 2, f"{v}%", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, labels, fontsize=8, color=INK)
    ax.set_ylim(0, 110)
    ax.set_ylabel("公開 eval 成功率（%）", fontsize=8, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.set_title("各模型在公開 eval 的成功率（100 次，seed 42，每個模型的 100 種擺法都相同）",
                 fontsize=9, color=INK, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "success_rate.png")
    plt.close(fig)


def fig_eval_vs_data(data, rollouts):
    fig, axes = plt.subplots(3, len(MODELS), figsize=(15, 9.4), dpi=150)
    rows = [("blue_cup", "藍杯位置"), ("pink_cup", "粉杯位置"), ("light", "燈光")]
    for c, (label, ds, ts) in enumerate(MODELS):
        d, eps = data[ds], rollouts[ts]
        nsucc = sum(e["status"] == "succeeded" for e in eps)
        for r, (key, rlab) in enumerate(rows):
            ax = axes[r, c]
            if key == "light":
                (xr, yr), n, m = LIGHT, LIGHT_N, LIGHT_MIN
                ev = np.array([e["factors"]["lighting"]["rect_light"] for e in eps])
                ax.set_xlim(*lim(xr, 400)); ax.set_ylim(*lim(yr, 250))
            else:
                (xr, yr), n, m = POSE[key], POSE_N, POSE_MIN
                ev = np.array([e["factors"]["object_position"][key][:2] for e in eps])
                ax.set_xlim(*lim(xr, 0.015)); ax.set_ylim(*lim(yr, 0.015)); ax.set_aspect("equal")
            grid(ax, xr, yr, n, counts(d, key), m)
            ax.scatter(d[key][:, 0], d[key][:, 1], s=3, color="#9c9c9c", alpha=0.35, lw=0, zorder=1)
            ok = np.array([e["status"] == "succeeded" for e in eps])
            ax.scatter(ev[ok, 0], ev[ok, 1], s=22, marker="o", facecolor=GOOD, edgecolor="white", lw=0.6, zorder=4)
            ax.scatter(ev[~ok, 0], ev[~ok, 1], s=26, marker="x", color=BAD, lw=1.4, zorder=5)
            if r == 0:
                ax.set_title(f"{label}\n成功 {nsucc}/100", fontsize=10, color=INK, loc="left")
            if c == 0:
                ax.set_ylabel(f"{rlab}\n" + ("色溫（K）" if key == "light" else "y（公尺）"), fontsize=9, color=INK)
            ax.set_xlabel("強度" if key == "light" else "x（公尺）", fontsize=7, color=INK2)
            style(ax)
    handles = [
        plt.Line2D([], [], marker="o", ls="", markerfacecolor=GOOD, markeredgecolor="white", markersize=7, label="eval 成功"),
        plt.Line2D([], [], marker="x", ls="", color=BAD, markersize=7, mew=1.4, label="eval 失敗"),
        plt.Line2D([], [], marker="o", ls="", color="#9c9c9c", markersize=4, label="訓練資料的一集示範"),
        Rectangle((0, 0), 1, 1, facecolor=COVER, edgecolor="#bbbbbb", label="訓練資料在這格達標"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "eval_vs_data.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {name: load(name) for _, name in DATASETS}
    rollouts, results = {}, {}
    for _, _, ts in MODELS:
        eps = [json.loads(l) for l in open(f"outputs/rollout/{ts}.jsonl")]
        eps = [e for e in eps if e.get("type") == "episode"]
        rollouts[ts] = eps
        results[ts] = (sum(e["status"] == "succeeded" for e in eps), len(eps))
    fig_distribution(data)
    fig_success_bar(results)
    fig_eval_vs_data(data, rollouts)
    print({k: v for k, v in results.items()})


if __name__ == "__main__":
    main()
