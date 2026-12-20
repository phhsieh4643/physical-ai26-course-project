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
BLUE_CUP, PINK_CUP, LIGHT_PT = "#257de0", "#e24d8b", "#3a3a3a"
GOOD, BAD = "#0aac23", "#dc3c3d"          # status colors, always paired with marker shape
COVER = "#cdebd3"                          # cell that meets the spec minimum
OUT = Path("report/figures/zh")

DATASETS = [("v1", "cup_v1"), ("v2", "cup_v2"), ("v3", "cup_v3"), ("final", "cup_final")]
MODELS = [  # label, training dataset, rollout log
    ("E1 基準模型（v1）", "cup_v1", "20261215-155055"),
    ("E2 分布補強模型（v2）", "cup_v2", "20261215-172021"),
    ("E3 等量對照模型（v3）", "cup_v3", "20261215-191619"),
    ("E4 訓練設定調整模型（v2）", "cup_v2", "20261216-003608"),
    ("完整補強模型（final，6 萬步）", "cup_final", "20261216-090251"),
]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8.5)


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


def fig_distribution(data, datasets=DATASETS, fname="dataset_distribution.png"):
    fig, axes = plt.subplots(len(datasets), 3, figsize=(11.5, 3.3 * len(datasets) + 0.4), dpi=150, squeeze=False)
    heads = ["藍杯的初始位置", "粉杯的初始位置", "光照條件（強度 × 色溫）"]
    for r, (tag, name) in enumerate(datasets):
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
            ax.scatter(pts[:, 0], pts[:, 1], s=6, color=col, alpha=0.5, lw=0, zorder=2)
            ok = sum(1 for v in cnt.values() if v >= m)
            ax.set_title(f"涵蓋分區 {ok}/{n * n}", fontsize=10, color=INK, loc="left")
            if r == 0:
                ax.text(0, 1.2, heads[c], transform=ax.transAxes, fontsize=12, color=INK, weight="bold")
            if c == 0:
                ax.text(-0.5, 0.5, f"{tag}\n（{len(pts)} 筆）", transform=ax.transAxes, fontsize=11.5,
                        color=INK, weight="bold", ha="center", va="center", linespacing=1.5)
            ax.set_xlabel("強度" if key == "light" else "x（公尺）", fontsize=9, color=INK2)
            ax.set_ylabel("色溫（K）" if key == "light" else "y（公尺）", fontsize=9, color=INK2)
            style(ax)
    fig.text(0.01, 0.004, "黑框 = 評估範圍；格線 = 驗證規格的分區；淺綠色分區 = 達到最低樣本數門檻（位置每區 ≥ 3 筆、光照每區 ≥ 5 筆），"
             "不代表模型已充分學習該區域；每個點 = 一筆示範的初始條件。", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0.06, 0.015, 1, 1))
    fig.savefig(OUT / fname)
    plt.close(fig)


def fig_success_bar(results, data):
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
    models = MODELS[:3]
    labels = [f"{m[0].split('（')[0]}\n（{m[1].replace('cup_', '')}，{len(data[m[1]]['light'])} 筆）" for m in models]
    vals = [results[m[2]][0] for m in models]
    x = np.arange(len(vals))
    ax.bar(x, vals, width=0.5, color=BLUE_CUP, zorder=2)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 2, f"{v}%", ha="center", fontsize=10, color=INK)
    ax.set_xticks(x, labels, fontsize=9.5, color=INK)
    ax.set_ylim(0, 100)
    ax.set_ylabel("官方任務成功率（%）", fontsize=9.5, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.set_title("訓練資料數量與分布範圍的比較（種子 42，各 100 回合）", fontsize=10, color=INK, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "success_rate.png")
    plt.close(fig)


def fig_eval_vs_data(data, rollouts, models=MODELS, fname="eval_vs_data.png"):
    fig, axes = plt.subplots(3, len(models), figsize=(3.4 * len(models) + 1.2, 10), dpi=150)
    rows = [("blue_cup", "藍杯位置"), ("pink_cup", "粉杯位置"), ("light", "光照條件")]
    for c, (label, ds, ts) in enumerate(models):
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
            ax.scatter(d[key][:, 0], d[key][:, 1], s=3, color="#b8b8b8", alpha=0.3, lw=0, zorder=1)
            ok = np.array([e["status"] == "succeeded" for e in eps])
            ax.scatter(ev[ok, 0], ev[ok, 1], s=34, marker="o", facecolor="#078a1c", edgecolor="white", lw=0.7, zorder=4)
            ax.scatter(ev[~ok, 0], ev[~ok, 1], s=40, marker="x", color=BAD, lw=1.6, zorder=5)
            if r == 0:
                ax.set_title(f"{label}\n官方任務成功率 {nsucc}%", fontsize=10.5, color=INK, loc="left")
            if c == 0:
                ax.set_ylabel(f"{rlab}\n" + ("色溫（K）" if key == "light" else "y（公尺）"), fontsize=9, color=INK)
            ax.set_xlabel("強度" if key == "light" else "x（公尺）", fontsize=8.5, color=INK2)
            style(ax)
    handles = [
        plt.Line2D([], [], marker="o", ls="", markerfacecolor="#078a1c", markeredgecolor="white", markersize=8, label="成功的評估回合"),
        plt.Line2D([], [], marker="x", ls="", color=BAD, markersize=8, mew=1.6, label="失敗的評估回合"),
        plt.Line2D([], [], marker="o", ls="", color="#b8b8b8", markersize=4, label="訓練資料（一點 = 一筆示範）"),
        Rectangle((0, 0), 1, 1, facecolor=COVER, edgecolor="#bbbbbb", label="達到最低樣本數門檻的分區"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / fname)
    plt.close(fig)


def fig_coverage_heatmaps(data, datasets=DATASETS, fname="coverage_heatmaps.png"):
    """附錄 C.3：各分區的示範筆數。同一欄使用相同色階；0 筆、未達門檻、達到門檻以不同顏色區分。"""
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    keys = [("blue_cup", "藍杯位置（門檻 ≥ 3 筆）"), ("pink_cup", "粉杯位置（門檻 ≥ 3 筆）"), ("light", "光照條件（門檻 ≥ 5 筆）")]
    greens = LinearSegmentedColormap.from_list("g", ["#d6f0db", "#1a7f37"])
    vmax = {k: max(max(counts(data[n], k).values()) for _, n in datasets) for k, _ in keys}
    fig, axes = plt.subplots(len(datasets), 3, figsize=(11, 3.1 * len(datasets) + 0.6), dpi=150, squeeze=False)
    for r, (tag, name) in enumerate(datasets):
        for c, (key, head) in enumerate(keys):
            ax = axes[r, c]
            n = LIGHT_N if key == "light" else POSE_N
            m = LIGHT_MIN if key == "light" else POSE_MIN
            cnt = counts(data[name], key)
            norm = Normalize(m, vmax[key])
            for i in range(n):
                for j in range(n):
                    v = cnt.get((i, j), 0)
                    fc = "#f4f4f4" if v == 0 else ("#fbd9b6" if v < m else greens(norm(v)))
                    ax.add_patch(Rectangle((i, j), 1, 1, fc=fc, ec="white", lw=2))
                    tc = "white" if v >= m and norm(v) > 0.55 else INK
                    ax.text(i + 0.5, j + 0.5, str(v), ha="center", va="center", fontsize=10 if n == 3 else 9, color=tc)
            ax.set_xlim(0, n); ax.set_ylim(0, n); ax.set_aspect("equal")
            (xr, yr) = LIGHT if key == "light" else POSE[key]
            fx = (lambda v: f"{v:.0f}") if key == "light" else (lambda v: f"{v:.2f}")
            ax.set_xticks(range(n + 1)); ax.set_xticklabels([fx(v) for v in np.linspace(*xr, n + 1)], fontsize=7.5, color=INK2)
            ax.set_yticks(range(n + 1)); ax.set_yticklabels([fx(v) for v in np.linspace(*yr, n + 1)], fontsize=7.5, color=INK2)
            ax.tick_params(length=2)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ok = sum(1 for v in cnt.values() if v >= m)
            ax.set_title(f"涵蓋分區 {ok}/{n * n}", fontsize=10, color=INK, loc="left")
            if r == 0:
                ax.text(0, 1.22, head, transform=ax.transAxes, fontsize=11.5, color=INK, weight="bold")
            if c == 0:
                ax.text(-0.42, 0.5, f"{tag}\n（{len(data[name]['light'])} 筆）", transform=ax.transAxes, fontsize=11,
                        color=INK, weight="bold", ha="center", va="center", linespacing=1.5)
            ax.set_xlabel("強度" if key == "light" else "x（公尺）", fontsize=8.5, color=INK2)
            ax.set_ylabel("色溫（K）" if key == "light" else "y（公尺）", fontsize=8.5, color=INK2)
    handles = [Rectangle((0, 0), 1, 1, fc="#f4f4f4", label="0 筆"), Rectangle((0, 0), 1, 1, fc="#fbd9b6", label="有資料但未達門檻"),
               Rectangle((0, 0), 1, 1, fc="#7fc28f", label="達到門檻（色階見上方，同一欄相同）")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0.07, 0.1, 1, 1))
    import matplotlib.cm as cm
    for c, (key, _) in enumerate(keys):
        m = LIGHT_MIN if key == "light" else POSE_MIN
        pos = axes[-1, c].get_position()
        cax = fig.add_axes([pos.x0, 0.062, pos.width, 0.008])
        cb = fig.colorbar(cm.ScalarMappable(norm=Normalize(m, vmax[key]), cmap=greens), cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=7.5, colors=INK2); cb.outline.set_visible(False)
        cb.set_label("達到門檻的分區：示範筆數", fontsize=8, color=INK2, labelpad=2)
    fig.savefig(OUT / fname)
    plt.close(fig)


# Section 7: the 2x2 ablation datasets and the dataset of the submitted model.
DATASETS_SEC7 = [("NN\n窄位置、窄光照", "cup_abl_NN"), ("NW\n窄位置、寬光照", "cup_abl_NW"),
                 ("WN\n寬位置、窄光照", "cup_abl_WN"), ("WW\n寬位置、寬光照", "cup_abl_WW")]


def main_sec7():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {name: load(name) for _, name in DATASETS_SEC7 + [("", "cup_rel2")]}
    fig_distribution(data, DATASETS_SEC7, "dataset_distribution_ablation.png")
    fig_distribution(data, [("cup_rel2", "cup_rel2")], "dataset_distribution_rel2.png")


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
    fig_coverage_heatmaps(data)
    fig_success_bar(results, data)
    fig_eval_vs_data(data, rollouts, MODELS[:3], "eval_vs_data.png")
    fig_eval_vs_data(data, rollouts, MODELS, "eval_vs_data_all.png")
    print({k: v for k, v in results.items()})


if __name__ == "__main__":
    import sys
    main_sec7() if "--sec7" in sys.argv else main()
