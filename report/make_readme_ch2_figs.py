"""Simplified Chapter-2 figures for README_zh.md (2026-12-22 revision).

Usage (from the repo root): PYTHONPATH=report .venv/bin/python report/make_readme_ch2_figs.py
Writes report/figures/zh/ch2_*.png:
  ch2_overview.png        two experiment groups and how each dataset follows from the previous one
  ch2_ranges.png          narrow vs wide sampling ranges (cup positions, lighting)
  ch2_dist_strategy.png   initial conditions of the three demonstration-strategy datasets
  ch2_dist_ablation.png   initial conditions of the four distribution-ablation datasets
  ch2_release_strip.png   release offset vs whether the stack survived (release-in-place model, 20 episodes)
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

import make_readme_figs as rf
import make_review_figs as vf

INK, INK2, GRID = rf.INK, rf.INK2, rf.GRID
BLUE_CUP, PINK_CUP, LIGHT_PT = rf.BLUE_CUP, rf.PINK_CUP, rf.LIGHT_PT
OUT = rf.OUT

WIDE = {"blue": ((8.80, 9.00), (6.38, 6.58)), "pink": ((9.00, 9.20), (6.38, 6.58)),
        "light": ((2500, 8000), (3000, 6500))}
NARROW = {"blue": ((8.90, 9.00), (6.47, 6.57)), "pink": ((9.09, 9.12), (6.45, 6.48)),
          "light": ((4500, 5500), (5300, 5900))}

STRATEGY = [("基本示範資料集", "cup_final"), ("原地釋放資料集", "cup_rel"), ("杯體對準資料集", "cup_rel2")]
ABLATION = [("位置窄、光照窄", "cup_abl_NN"), ("位置窄、光照寬", "cup_abl_NW"),
            ("位置寬、光照窄", "cup_abl_WN"), ("位置寬、光照寬", "cup_abl_WW")]


def box(ax, x, y, w, h, lines, edge=INK2, face="white", lw=1.0, ls="-", bold_first=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=face, edgecolor=edge, lw=lw, ls=ls))
    n = len(lines)
    for i, t in enumerate(lines):
        yy = y + h * (n - i) / (n + 1)
        ax.text(x + w / 2, yy, t, ha="center", va="center", fontsize=11 if i == 0 else 9.5,
                color=INK if i == 0 else INK2, weight="bold" if (i == 0 and bold_first) else "normal")


def arrow(ax, x0, y0, x1, y1, label=None, side="right"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14,
                                 color=INK2, lw=1.2, shrinkA=0, shrinkB=0))
    if label:
        dx = 0.12 if side == "right" else -0.12
        ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2, label, ha="left" if side == "right" else "right",
                va="center", fontsize=9.5, color=BLUE_CUP, linespacing=1.5)


def overview():
    D = 1.5  # room for the fifth dataset (slow placement) at the bottom of group 1
    fig, ax = plt.subplots(figsize=(13.2, 7.2 + D), dpi=170)
    ax.set_xlim(0, 13.2); ax.set_ylim(0, 7.2 + D); ax.axis("off")
    # ---- group 1
    ax.text(0.2, 6.95 + D, "實驗一：示範策略比較", fontsize=13, weight="bold", color=INK)
    ax.text(0.2, 6.6 + D, "固定：寬取樣範圍、約 1,200 筆　　改變：示範策略", fontsize=9.5, color=INK2)
    w, h, x = 4.2, 0.95, 0.6
    ys = [5.35 + D, 3.85 + D, 2.35 + D, 0.85 + D, 0.85]
    box(ax, x, ys[0], w, h, ["起點：課程預設範圍 151 筆", "窄取樣範圍、原始示範程式 → 官方任務成功率 2%"],
        ls="--", face="#f6f6f6")
    box(ax, x, ys[1], w, h, ["基本示範資料集（cup_final）", "1,189 筆｜寬取樣範圍＋位置對準"])
    box(ax, x, ys[2], w, h, ["原地釋放資料集（cup_rel）", "1,202 筆｜＋夾爪在原地打開後才抬升"])
    box(ax, x, ys[3], w, h, ["杯體對準資料集（cup_rel2）", "1,204 筆｜＋以藍杯中心對準粉杯中心"])
    box(ax, x, ys[4], w, h, ["緩降放置資料集（cup_slow）", "1,207 筆｜＋緩慢放下，坐穩後才打開夾爪｜最終提交"],
        edge=BLUE_CUP, lw=2.0)
    labels = ["評估條件多不在訓練範圍內\n→ 擴大取樣範圍", "釋放時手臂仍在側移，把藍杯推偏\n→ 改為原地釋放",
              "藍杯在夾爪中偏移，放下時仍有偏差\n→ 改為對準藍杯中心",
              "對準改善，但放下後隨即滑落、傾倒\n→ 改為緩慢放下，坐穩後才打開夾爪"]
    for i, lab in enumerate(labels):
        arrow(ax, x + w / 2, ys[i], x + w / 2, ys[i + 1] + h, lab)
    # ---- group 2
    gx = 7.6
    ax.text(gx - 0.4, 6.95 + D, "實驗二：資料分布比較（2 × 2 消融）", fontsize=13, weight="bold", color=INK)
    ax.text(gx - 0.4, 6.6 + D, "固定：杯體對準示範、約 250 筆　　改變：杯體位置與光照的取樣範圍", fontsize=9.5, color=INK2)
    ax.text(gx - 0.4, 6.2 + D, "動機：從 151 筆到基本示範資料集，取樣範圍、示範程式與筆數同時改變，\n"
            "無法判斷杯體位置與光照兩項取樣範圍各自的影響。", fontsize=9.5, color=INK2, va="top", linespacing=1.6)
    cw, ch = 2.3, 1.2
    cx = [gx + 0.7, gx + 0.7 + cw + 0.2]
    cy = [3.75 + D, 2.35 + D]
    ax.text(cx[0] + cw / 2, 5.1 + D, "光照窄", ha="center", fontsize=11, weight="bold", color=INK)
    ax.text(cx[1] + cw / 2, 5.1 + D, "光照寬", ha="center", fontsize=11, weight="bold", color=INK)
    ax.text(gx + 0.5, cy[0] + ch / 2, "位置窄", ha="right", va="center", fontsize=11, weight="bold", color=INK)
    ax.text(gx + 0.5, cy[1] + ch / 2, "位置寬", ha="right", va="center", fontsize=11, weight="bold", color=INK)
    cells = [[("位置窄、光照窄", "cup_abl_NN｜250 筆", "對照組"), ("位置窄、光照寬", "cup_abl_NW｜251 筆", "只擴大光照")],
             [("位置寬、光照窄", "cup_abl_WN｜250 筆", "只擴大位置"), ("位置寬、光照寬", "cup_abl_WW｜251 筆", "兩項皆擴大")]]
    for r in range(2):
        for c in range(2):
            box(ax, cx[c], cy[r], cw, ch, list(cells[r][c]))
    nb_y, nb_h = ys[3] + 0.1, 0.75
    box(ax, cx[0], nb_y, 2 * cw + 0.2, nb_h, ["四個資料集皆使用杯體對準示範程式"], face="#f6f6f6", bold_first=False)
    arrow(ax, x + w, nb_y + nb_h / 2, cx[0], nb_y + nb_h / 2, None)
    ax.text((x + w + cx[0]) / 2, nb_y + nb_h / 2 + 0.15, "沿用示範程式", fontsize=9.5, color=BLUE_CUP, ha="center")
    fig.savefig(OUT / "ch2_overview.png", bbox_inches="tight")
    plt.close(fig)


def ranges():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=170, gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    for key, col, name in (("blue", BLUE_CUP, "藍杯"), ("pink", PINK_CUP, "粉杯")):
        (x0, x1), (y0, y1) = WIDE[key]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=col, alpha=0.12, edgecolor=col, lw=1.4))
        (a0, a1), (b0, b1) = NARROW[key]
        ax.add_patch(Rectangle((a0, b0), a1 - a0, b1 - b0, facecolor=col, alpha=0.55, edgecolor=col, lw=1.4))
        ax.text((x0 + x1) / 2, y0 + 0.006, f"{name}：寬 20 × 20 cm", ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.annotate("藍杯：窄\n10 × 10 cm\n（寬範圍的 25%）", xy=(8.90, 6.50), xytext=(8.81, 6.50), fontsize=9, color=INK,
                va="center", ha="left", linespacing=1.35, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.annotate("粉杯：窄\n3 × 3 cm\n（寬範圍的 2%）", xy=(9.12, 6.475), xytext=(9.135, 6.53), fontsize=9, color=INK,
                va="center", ha="left", linespacing=1.35, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlim(8.78, 9.22); ax.set_ylim(6.36, 6.60); ax.set_aspect("equal")
    ax.set_xlabel("x（公尺）", fontsize=9, color=INK2); ax.set_ylabel("y（公尺）", fontsize=9, color=INK2)
    ax.set_title("(a) 杯體初始位置（俯視；機械手臂位於下方 y = 6.00 處）", fontsize=10.5, color=INK, loc="left")
    rf.style(ax)
    ax = axes[1]
    (x0, x1), (y0, y1) = WIDE["light"]
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=LIGHT_PT, alpha=0.10, edgecolor=LIGHT_PT, lw=1.4))
    (a0, a1), (b0, b1) = NARROW["light"]
    ax.add_patch(Rectangle((a0, b0), a1 - a0, b1 - b0, facecolor=LIGHT_PT, alpha=0.6, edgecolor=LIGHT_PT, lw=1.4))
    ax.text(5250, 3150, "寬：強度 2500～8000、色溫 3000～6500 K", ha="center", fontsize=9.5, color=INK)
    ax.annotate("窄：強度 4500～5500\n色溫 5300～5900 K\n（寬範圍的 3%）", xy=(5500, 5500), xytext=(5900, 4500),
                fontsize=9, color=INK, va="center", ha="left", linespacing=1.35,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlim(2200, 8300); ax.set_ylim(2800, 6700)
    ax.set_xlabel("光照強度（RectLight intensity）", fontsize=9, color=INK2); ax.set_ylabel("色溫（K）", fontsize=9, color=INK2)
    ax.set_title("(b) 光照條件", fontsize=10.5, color=INK, loc="left")
    rf.style(ax)
    fig.text(0.01, 0.015, "淺色＝寬（與官方評估範圍相同）；深色＝窄（課程預設範圍）。百分比為窄範圍占寬範圍的面積比例。",
             fontsize=9.5, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "ch2_ranges.png")
    plt.close(fig)


def dist(datasets, fname):
    data = {n: rf.load(n) for _, n in datasets}
    k = len(datasets)
    fig, axes = plt.subplots(2, k, figsize=(3.6 * k, 6.6), dpi=170, squeeze=False,
                             gridspec_kw={"height_ratios": [1, 1.05]})
    for c, (label, name) in enumerate(datasets):
        d = data[name]
        ax = axes[0, c]
        for key, col in (("blue", BLUE_CUP), ("pink", PINK_CUP)):
            (x0, x1), (y0, y1) = WIDE[key]
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=INK, lw=0.9))
        ax.scatter(d["blue_cup"][:, 0], d["blue_cup"][:, 1], s=4, color=BLUE_CUP, alpha=0.45, lw=0)
        ax.scatter(d["pink_cup"][:, 0], d["pink_cup"][:, 1], s=4, color=PINK_CUP, alpha=0.45, lw=0)
        ax.set_xlim(8.78, 9.22); ax.set_ylim(6.36, 6.60); ax.set_aspect("equal")
        ax.set_xticks([8.8, 9.0, 9.2]); ax.set_yticks([6.4, 6.5])
        ax.set_title(f"{label}（{len(d['blue_cup']):,} 筆）", fontsize=11, color=INK, weight="bold")
        rf.style(ax)
        ax = axes[1, c]
        (x0, x1), (y0, y1) = WIDE["light"]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=INK, lw=0.9))
        ax.scatter(d["light"][:, 0], d["light"][:, 1], s=4, color=LIGHT_PT, alpha=0.45, lw=0)
        ax.set_xlim(2200, 8300); ax.set_ylim(2800, 6700)
        rf.style(ax)
        if c == 0:
            axes[0, c].text(-0.42, 0.5, "杯體\n初始位置", transform=axes[0, c].transAxes, ha="center", va="center",
                            fontsize=11, weight="bold", color=INK, linespacing=1.4)
            ax.text(-0.42, 0.5, "光照\n條件", transform=ax.transAxes, ha="center", va="center",
                    fontsize=11, weight="bold", color=INK, linespacing=1.4)
        axes[0, c].set_ylabel("y（公尺）", fontsize=8.5, color=INK2)
        ax.set_ylabel("色溫（K）", fontsize=8.5, color=INK2)
        axes[0, c].set_xlabel("x（公尺）", fontsize=8.5, color=INK2)
        ax.set_xlabel("光照強度", fontsize=8.5, color=INK2)
    fig.text(0.01, 0.005, "每個點＝一筆示範開始時的條件。上排：藍點為藍杯、粉點為粉杯；下排：灰點為光照。黑框＝官方評估範圍。",
             fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0.05, 0.03, 1, 1))
    fig.savefig(OUT / fname)
    plt.close(fig)


def release_strip():
    rows = vf.release_rows()
    fig, ax = plt.subplots(figsize=(9.8, 4.2), dpi=190)
    rng = np.random.default_rng(0)
    for xy, _, ok, _ in rows:
        yv = (3 if ok else 2) + rng.uniform(-0.15, 0.15)
        if ok:
            ax.scatter(xy, yv, s=46, color=BLUE_CUP, edgecolor="white", lw=1.0, zorder=3)
        else:
            ax.scatter(xy, yv, s=54, color=vf.ORANGE, marker="X", edgecolor="white", lw=0.8, zorder=3)
    ax.plot([1.2, 1.2], [1.6, 3.75], color=INK2, lw=0.8, ls="--")
    lo = [r for r in rows if r[0] < 1.2]; hi = [r for r in rows if r[0] >= 1.2]
    ax.text(1.17, 3.6, f"偏差 < 1.2 cm：{len(lo)} 回合中 {sum(not r[2] for r in lo)} 回合傾倒", ha="right", va="center",
            fontsize=9, color=INK)
    ax.text(1.23, 3.6, f"偏差 ≥ 1.2 cm：{len(hi)} 回合中 {sum(not r[2] for r in hi)} 回合傾倒", ha="left", va="center",
            fontsize=9, color=INK)
    ax.axhline(1.5, color=GRID, lw=1.0)
    for yv, (a0, a1), col, txt in ((1.0, (0.74, 1.48), vf.ORANGE, "0.74～1.48 cm"), (0.4, (0.2, 0.8), BLUE_CUP, "0.2～0.8 cm")):
        ax.plot([a0, a1], [yv, yv], color=col, lw=7, solid_capstyle="butt", alpha=0.75)
        ax.text(a1 + 0.04, yv, txt, va="center", fontsize=9, color=INK)
    ok_n = sum(r[2] for r in rows)
    ax.set_yticks([0.4, 1.0, 2, 3])
    ax.set_yticklabels(["示範資料：杯體對準\n（12 筆測試）", "示範資料：原地釋放\n（4 筆檢查）",
                        f"模型：第 14 秒已傾倒\n（{len(rows) - ok_n} 回合）", f"模型：第 14 秒仍疊好\n（{ok_n} 回合）"],
                       fontsize=9)
    for t in ax.get_yticklabels():
        t.set_linespacing(1.5)
    ax.set_ylim(0.0, 3.85); ax.set_xlim(0, 2.5)
    ax.set_xlabel("藍杯第一次被放開時，兩杯中心的水平偏差（cm）", fontsize=9.5, color=INK2)
    ax.set_title("上：原地釋放模型（50 步）的 20 個評估回合（每個記號為一個回合）；下：示範資料本身的釋放偏差範圍",
                 fontsize=9.5, color=INK, loc="left")
    vf.style(ax, grid="x")
    fig.tight_layout()
    fig.savefig(OUT / "ch2_release_strip.png")
    plt.close(fig)


if __name__ == "__main__" and not {"--all7", "--start"} & set(__import__("sys").argv):
    overview()
    ranges()
    dist(STRATEGY, "ch2_dist_strategy.png")
    dist(ABLATION, "ch2_dist_ablation.png")
    release_strip()


# All eight datasets (cup_slow added 2026-12-24) in the original figure style (user request 2026-12-22: compare them in one figure).
ALL7 = [("基本示範\n資料集", "cup_final"), ("原地釋放\n資料集", "cup_rel"), ("杯體對準\n資料集", "cup_rel2"),
        ("緩降放置\n資料集", "cup_slow"),
        ("位置窄、\n光照窄", "cup_abl_NN"), ("位置窄、\n光照寬", "cup_abl_NW"),
        ("位置寬、\n光照窄", "cup_abl_WN"), ("位置寬、\n光照寬", "cup_abl_WW")]
GROUPS = [(0, "實驗一：示範策略比較"), (4, "實驗二：資料分布比較")]


def all_seven():
    data = {n: rf.load(n) for _, n in ALL7}
    rf.fig_distribution(data, ALL7, "ch2_distribution_all.png", GROUPS)
    rf.fig_coverage_heatmaps(data, ALL7, "fig06_dataset_coverage.png", GROUPS)


if __name__ == "__main__" and "--all7" in __import__("sys").argv:
    all_seven()


# Starting model (course default range, 151 demos) vs basic-demo model: evaluation episodes over the training data.
def start_vs_basic():
    import json
    models = [("起點模型（課程預設範圍 151 筆）", "cup_v1", "20261215-155055"),
              ("基本示範模型（6 萬步）", "cup_final", "20261216-090251")]
    data = {n: rf.load(n) for _, n, _ in models}
    rollouts = {}
    for _, _, ts in models:
        eps = [json.loads(l) for l in open(f"outputs/rollout/{ts}.jsonl")]
        rollouts[ts] = [e for e in eps if e.get("type") == "episode"]
    rf.fig_eval_vs_data(data, rollouts, models, "fig05_baseline_vs_final_coverage.png")


if __name__ == "__main__" and "--start" in __import__("sys").argv:
    start_vs_basic()
