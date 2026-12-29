"""README_zh 第三輪修改新增的圖（中文）。

用法：.venv/bin/python report/make_review_figs.py
輸出到 report/figures/zh/：
  flow_loop.png            研究流程（評估回饋循環）
  h50_timeline.png         動作序列預測與執行方式（100 步 vs 50 步）
  data_distribution_interaction.png  消融實驗：杯體位置 × 光照的交互作用圖
  loss_vs_success.png      最終訓練損失與官方任務成功率
  tradeoff_scatter.png     官方任務成功率 vs 第 14 秒堆疊成功率
  release_scatter.png      首次釋放時的水平偏差與傾斜角度（trace_rel 的 20 回合）
數據：report/seed_stats.json（5 個評估種子）、report/rollout_frames/trace_rel/ep*/trace.txt。
"""
import glob
import json
import sys
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

for fam in ("Noto Sans CJK TC", "Noto Sans CJK JP", "Noto Sans CJK SC"):
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
plt.rcParams["axes.unicode_minus"] = False

OUT = Path("report/figures/zh")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SEED = json.load(open("report/seed_stats.json"))
STACK = "第 14 秒堆疊成功率"
OFFICIAL = "官方任務成功率"


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    if grid:
        ax.grid(True, axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", OUT / name)


def m(key, metric):
    return SEED[key][metric]["mean"], SEED[key][metric]["sd"]


# ---------------------------------------------------------------- 1. 研究流程循環
def flow_loop():
    fig, ax = plt.subplots(figsize=(11.5, 3.9), dpi=200)
    ax.set_xlim(0, 130); ax.set_ylim(0, 42); ax.axis("off")
    steps = [  # (x, y, text, color)
        (2, 26, "蒐集示範資料\n（自動示範程式）", "#e8f0fb"),
        (27, 26, "資料分布\n涵蓋程度評估", "#e8f0fb"),
        (52, 26, "訓練 ACT 模型", "#e8f0fb"),
        (77, 26, "開發驗證評估\n（種子 42、7）\n兩項成功率", "#e8f0fb"),
        (77, 3, "失敗案例與\n資料分布比對", "#fdf1dc"),
        (27, 3, "補充示範資料\n或修改示範策略", "#fdf1dc"),
        (106, 26, "選定最終提交模型\n與評估設定", "#e3f4ea"),
        (106, 3, "獨立測試\n（種子 1、2、3）\n不再回饋修改", "#e3f4ea"),
    ]
    w, h = 21, 12
    for x, y, t, fc in steps:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5",
                                    fc=fc, ec="#8c959f", lw=0.9))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9.5, color=INK, linespacing=1.5)

    def arr(x0, y0, x1, y1, rad=0.0, color=INK2):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, shrinkA=0, shrinkB=0,
                                    connectionstyle=f"arc3,rad={rad}"))
    arr(23.3, 32, 26.7, 32); arr(48.3, 32, 51.7, 32); arr(73.3, 32, 76.7, 32)
    arr(87.5, 25.7, 87.5, 15.3, color="#9a6700")
    arr(76.7, 9, 48.3, 9, color="#9a6700")
    arr(27, 9, 12.5, 25.7, rad=-0.3, color="#9a6700")
    arr(98.3, 32, 105.7, 32, color="#1a7f37"); arr(116.5, 25.7, 116.5, 15.3, color="#1a7f37")
    ax.text(62.5, 11, "未達目標：評估回饋", ha="center", fontsize=9, color="#9a6700")
    ax.text(102, 33.2, "達到\n目標", ha="center", va="bottom", fontsize=8.5, color="#1a7f37")
    save(fig, "flow_loop.png")


# ---------------------------------------------------------------- 2. h50 時間軸
def h50_timeline():
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.0), dpi=200, sharex=True,
                             gridspec_kw=dict(width_ratios=[1, 1]))
    rows = [("(a) 每 100 步重新預測（預設）", 100), ("(b) 每 50 步重新預測（50 步）", 50)]
    for ax, (title, k) in zip(axes, rows):
        starts = list(range(0, 200, k))
        n = len(starts)
        for i, t0 in enumerate(starts):
            y = n - 1 - i
            ax.barh(y, k, left=t0, height=0.62, color=BLUE, alpha=0.9, edgecolor="white")
            if k < 100:
                ax.barh(y, 100 - k, left=t0 + k, height=0.62, color="none", edgecolor="#9aa4ae", hatch="////", lw=0.6)
            ax.plot(t0, y, marker="v", color=ORANGE, ms=6, zorder=4)
        ax.set_yticks(range(n)); ax.set_yticklabels([f"第 {n - y} 次預測" for y in range(n)], fontsize=8.5)
        ax.set_xlim(0, 250); ax.set_ylim(-0.6, n - 0.4)
        ax.set_xticks([0, 50, 100, 150, 200, 250])
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("控制步（60 Hz）", fontsize=8.5, color=INK2)
        style(ax, grid="x")
    fig.legend(handles=[Patch(color=BLUE, alpha=0.9, label="實際執行的預測動作"),
                        Patch(facecolor="none", edgecolor="#9aa4ae", hatch="////", label="已預測但捨棄的動作"),
                        plt.Line2D([0], [0], marker="v", ls="", color=ORANGE, ms=6, label="取得新觀測，預測未來 100 個控制步")],
               fontsize=8.5, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    save(fig, "h50_timeline.png")


# ---------------------------------------------------------------- 3. 消融交互作用圖
def abl_interaction():
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), dpi=200, sharey=True)
    for ax, metric, title in [(axes[0], "official", "(a) " + OFFICIAL), (axes[1], "stable", "(b) " + STACK)]:
        for light, color, keys in [("窄光照範圍", BLUE, ("abl_NN", "abl_WN")), ("寬光照範圍", ORANGE, ("abl_NW", "abl_WW"))]:
            ys = [m(k, metric)[0] for k in keys]; es = [m(k, metric)[1] for k in keys]
            ax.errorbar([0, 1], ys, yerr=es, color=color, lw=2, marker="o" if light == "窄光照範圍" else "s",
                        ms=6, mec="white", mew=1.2, capsize=3, elinewidth=1)
            ax.annotate(f"{light} {ys[1]:.1f}%", (1, ys[1]), textcoords="offset points",
                        xytext=(8, 6 if light == "寬光照範圍" else -10), fontsize=8.5, color=INK)
            ax.annotate(f"{ys[0]:.1f}%", (0, ys[0]), textcoords="offset points",
                        xytext=(-34, 8 if light == "窄光照範圍" else -4), fontsize=8.5, color=color)
        ax.set_xticks(range(len(groups))); ax.set_xticklabels(["窄位置範圍", "寬位置範圍"], fontsize=9)
        ax.set_xlabel("杯體位置取樣範圍", fontsize=8.5, color=INK2)
        ax.set_xlim(-0.45, 1.8); ax.set_ylim(0, 100)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        style(ax)
    axes[0].set_ylabel("成功率（%）", fontsize=8.5, color=INK2)
    save(fig, "data_distribution_interaction.png")


# ---------------------------------------------------------------- 4. 訓練損失 vs 成功率
def loss_vs_success():
    pts = [("基準 E1", 0.035, 2, BLUE), ("分布補強 E2", 0.040, 81, BLUE), ("等量對照 E3", 0.037, 4, BLUE),
           ("NN", 0.038, SEED["abl_NN"]["official"]["per_seed"]["42"], AQUA), ("NW", 0.038, SEED["abl_NW"]["official"]["per_seed"]["42"], AQUA),
           ("WN", 0.040, SEED["abl_WN"]["official"]["per_seed"]["42"], AQUA), ("WW", 0.039, SEED["abl_WW"]["official"]["per_seed"]["42"], AQUA),
           ("完整補強（12 萬步權重）", 0.035, 94, ORANGE), ("杯體對準 8 萬步", 0.038, 100, ORANGE)]
    off = {"基準 E1": (-6, 6), "等量對照 E3": (-28, 8), "NN": (-20, 6), "NW": (7, 6),
           "分布補強 E2": (6, -10), "WN": (-22, 4), "WW": (6, 2), "完整補強（12 萬步權重）": (6, -10), "杯體對準 8 萬步": (6, 0)}
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    for name, x, y, c in pts:
        aug = c == ORANGE  # 完整補強、杯體對準模型開啟影像增強
        ax.scatter(x, y, s=52, color=c, marker="s" if aug else "o", edgecolor="white", lw=1.2, zorder=3)
        ax.annotate(name, (x, y), textcoords="offset points", xytext=off[name], fontsize=7.5, color=INK)
    ax.set_xlim(0.0335, 0.0415); ax.set_ylim(-5, 108)
    ax.set_xlabel("最終訓練損失（最後 200 個訓練步的平均）", fontsize=8.5, color=INK2); ax.set_ylabel(OFFICIAL + "（%）", fontsize=8.5, color=INK2)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0], [0], marker="o", ls="", color=c, label=l, ms=6) for c, l in
                       [(BLUE, "E1～E3（4 萬步，關閉增強）"), (AQUA, "消融模型 NN～WW（4 萬步，關閉增強）")]] +
                      [Line2D([0], [0], marker="s", ls="", color=ORANGE, label="完整補強、杯體對準模型（開啟增強）", ms=6)],
              fontsize=7.5, frameon=False, loc="center right")
    style(ax, grid="both")
    save(fig, "loss_vs_success.png")


# ---------------------------------------------------------------- 5. 雙指標權衡散點圖
TRADE_NAMES = ["完整補強模型（基準示範策略）", "釋放策略模型", "杯體對準模型", "緩降放置模型"]


def tradeoff_scatter(fname="tradeoff_scatter.png"):
    cfg = [("final60k", "100 步", BLUE, "o"), ("final60k_h50", "50 步", BLUE, "^"),
           ("rel80k", "100 步", AQUA, "o"), ("rel80k_h50", "50 步", AQUA, "^"),
           ("rel2_80k", "100 步", ORANGE, "o"), ("rel2_80k_h50", "50 步", ORANGE, "^")]
    off = {"final60k": (8, -14), "final60k_h50": (-34, 8), "rel80k": (-36, -14), "rel80k_h50": (8, -14),
           "rel2_80k": (-14, -18), "rel2_80k_h50": (-38, -18)}
    if "slow80k" in SEED:
        cfg.append(("slow80k", "100 步（最終提交）", YELLOW, "o")); off["slow80k"] = (-96, 6)
    fig, ax = plt.subplots(figsize=(8.2, 4.0), dpi=200)
    for k, name, c, mk in cfg:
        (x, xe), (y, ye) = m(k, "official"), m(k, "stable")
        ax.errorbar(x, y, xerr=xe, yerr=ye, color=c, marker=mk, ms=8, mec="white", mew=1.2,
                    elinewidth=0.9, capsize=2.5, ls="none", zorder=3)
        ax.annotate(name, (x, y), textcoords="offset points", xytext=off[k], fontsize=7.5, color=INK)
    pts = [(m(k, "official")[0], m(k, "stable")[0]) for k, *_ in cfg]
    front = sorted(p for p in pts if not any(q != p and q[0] >= p[0] and q[1] >= p[1] for q in pts))
    ax.plot([p[0] for p in front], [p[1] for p in front], color=INK2, lw=1, ls="--", zorder=1)
    ax.set_xlim(90, 101.5); ax.set_ylim(30, 90)
    ax.set_xlabel(OFFICIAL + "（%）", fontsize=8.5, color=INK2); ax.set_ylabel(STACK + "（%）", fontsize=8.5, color=INK2)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0], [0], marker="s", ls="", color=BLUE, label=TRADE_NAMES[0], ms=7),
                       Line2D([0], [0], marker="s", ls="", color=AQUA, label=TRADE_NAMES[1], ms=7),
                       Line2D([0], [0], marker="s", ls="", color=ORANGE, label=TRADE_NAMES[2], ms=7),
                       Line2D([0], [0], marker="s", ls="", color=YELLOW, label=TRADE_NAMES[3], ms=7),
                       Line2D([0], [0], marker="o", ls="", color=INK2, label="每 100 步重新預測", ms=6),
                       Line2D([0], [0], marker="^", ls="", color=INK2, label="每 50 步重新預測", ms=6),
                       Line2D([0], [0], color=INK2, ls="--", lw=1, label="Pareto 前緣（依平均值）")],
              fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    style(ax, grid="both")
    save(fig, fname)


# ---------------------------------------------------------------- 6. 釋放偏差散點圖
def release_rows():
    rows = []
    for d in sorted(glob.glob("report/rollout_frames/trace_rel/ep*")):
        L = [list(map(float, l.split())) for l in open(f"{d}/trace.txt")]
        closed, rel = False, None
        for r in L:
            if not closed and r[8] < 0.5:
                closed = True
            elif closed and r[8] > 0.5:
                rel = r
                break
        last = L[-1]
        ok = math.hypot(last[1], last[2]) <= 0.02 and 0.08 <= last[3] <= 0.10
        flips = sum(1 for a, b in zip(L, L[1:]) if (a[8] > 0.5) != (b[8] > 0.5))
        rows.append((math.hypot(rel[1], rel[2]) * 100, rel[4], ok, flips))
    return rows



def loss_vs_success_new():
    """Final training loss vs official success (seed 42), new README names; no E1-E3."""
    pts = [("位置窄、光照窄", 0.038, SEED["abl_NN"]["official"]["per_seed"]["42"], AQUA, (-82, 6)),
           ("位置窄、光照寬", 0.038, SEED["abl_NW"]["official"]["per_seed"]["42"], AQUA, (8, 4)),
           ("位置寬、光照窄", 0.040, SEED["abl_WN"]["official"]["per_seed"]["42"], AQUA, (8, -4)),
           ("位置寬、光照寬", 0.039, SEED["abl_WW"]["official"]["per_seed"]["42"], AQUA, (-70, -30)),
           ("基本示範模型（12 萬步）", 0.035, 94, ORANGE, (8, -16)),
           ("原地釋放模型（8 萬步）", 0.039, 95, ORANGE, (8, 2)),
           ("杯體對準模型（8 萬步）", 0.038, 100, ORANGE, (-150, 4)),
           ("緩降放置模型（8 萬步）", 0.034, 98, ORANGE, (8, -4))]
    XLIM_NEW = (0.0325, 0.0415)
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=200)
    for name, x, y, c, o in pts:
        ax.scatter(x, y, s=52 if c == ORANGE else 40, color=c, marker="s" if c == ORANGE else "o", edgecolor="white",
                   lw=1.2, zorder=3 if c == ORANGE else 4)
        lead = dict(arrowstyle="-", color=INK2, lw=0.6) if name == "位置寬、光照寬" else None
        ax.annotate(name, (x, y), textcoords="offset points", xytext=o, fontsize=7.5, color=INK, arrowprops=lead)
    ax.set_xlim(*XLIM_NEW); ax.set_ylim(-5, 108)
    ax.set_xlabel("最終訓練損失（最後 200 個訓練步的平均）", fontsize=8.5, color=INK2); ax.set_ylabel(OFFICIAL + "（%）", fontsize=8.5, color=INK2)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0], [0], marker="o", ls="", color=AQUA, label="實驗二的模型（4 萬步，關閉影像增強）", ms=6),
                       Line2D([0], [0], marker="s", ls="", color=ORANGE, label="實驗一的模型（開啟影像增強）", ms=6)],
              fontsize=7.5, frameon=False, loc="center right")
    style(ax, grid="both")
    save(fig, "new_loss_vs_success.png")

RELEASE_TITLE = "釋放策略模型"


def release_scatter(fname="release_scatter.png"):
    rows = release_rows()
    fig, ax = plt.subplots(figsize=(7.8, 3.7), dpi=200)
    for xy, tilt, ok, flips in rows:
        if ok:
            ax.scatter(xy, tilt, s=48, color=BLUE, edgecolor="white", lw=1.2, zorder=3)
        else:
            ax.scatter(xy, tilt, s=56, color=ORANGE, marker="X", edgecolor="white", lw=0.8, zorder=3)
            if flips > 2:
                ax.scatter(xy, tilt, s=190, facecolor="none", edgecolor=INK2, lw=0.9, zorder=2)
    ax.axvline(1.2, color=INK2, lw=0.8, ls="--")
    ax.text(1.23, 7.3, "1.2 cm（觀察後選定的分析分界）", fontsize=7.5, color=INK2)
    lo = [r for r in rows if r[0] < 1.2]; hi = [r for r in rows if r[0] >= 1.2]
    ax.text(0.6, 8.25, f"未維持堆疊 {sum(not r[2] for r in lo)}/{len(lo)}", ha="center", fontsize=8, color=INK)
    ax.text(1.85, 8.25, f"未維持堆疊 {sum(not r[2] for r in hi)}/{len(hi)}", ha="center", fontsize=8, color=INK)
    ax.set_xlabel("首次釋放時兩杯的水平偏差（cm）", fontsize=8.5, color=INK2)
    ax.set_ylabel("首次釋放時藍杯的傾斜角度（°）", fontsize=8.5, color=INK2)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0], [0], marker="o", ls="", color=BLUE, label="第 14 秒仍維持堆疊", ms=7),
                       Line2D([0], [0], marker="X", ls="", color=ORANGE, label="第 14 秒未維持堆疊", ms=7),
                       Line2D([0], [0], marker="o", ls="", mfc="none", mec=INK2, label="夾爪反覆開合", ms=10)],
              fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_title(f"{RELEASE_TITLE}（50 步）的 {len(rows)} 個評估回合", fontsize=9.5, color=INK, loc="left")
    ax.set_xlim(0, 2.5); ax.set_ylim(2.5, 8.6)
    style(ax, grid="both")
    save(fig, fname)
    ok = [r for r in rows if r[2]]; bad = [r for r in rows if not r[2]]
    print(f"stacked {len(ok)}: xy {sum(r[0] for r in ok)/len(ok):.2f} cm, tilt {sum(r[1] for r in ok)/len(ok):.1f}")
    print(f"toppled {len(bad)}: xy {sum(r[0] for r in bad)/len(bad):.2f} cm, tilt {sum(r[1] for r in bad)/len(bad):.1f}, "
          f"repeated gripper {sum(r[3] > 2 for r in bad)}")


# ---------------------------------------------------------------- 7. 影像增強（兩項指標分開）
def aug_split(fname="aug_split.png", groups=None, names=("關閉影像增強", "開啟影像增強"), width=8):
    fig, axes = plt.subplots(1, 2, figsize=(width, 3.2), dpi=200, sharey=True)
    groups = groups or [("WN\n窄光照範圍", "abl_WN", "abl_WN_aug"), ("WW\n寬光照範圍", "abl_WW", "abl_WW_aug")]
    for ax, metric, title in [(axes[0], "official", "(a) " + OFFICIAL), (axes[1], "stable", "(b) " + STACK)]:
        for i, (lab, k0, k1) in enumerate(groups):
            for dx, k, c, name in [(-0.19, k0, BLUE, names[0]), (0.19, k1, ORANGE, names[1])]:
                y, e = m(k, metric)
                ax.bar(i + dx, y, width=0.34, color=c, label=name if i == 0 else None)
                ax.errorbar(i + dx, y, yerr=e, color=INK, lw=0.9, capsize=3)
                ax.text(i + dx, y + e + 2, f"{y:.1f}", ha="center", fontsize=7.5, color=INK)
        ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups], fontsize=8.5, linespacing=1.4)
        ax.set_ylim(0, 105); ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        style(ax)
    axes[0].set_ylabel("成功率（%）", fontsize=8.5, color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    save(fig, fname)


# ---------------------------------------------------------------- 8. 兩項指標的判定方式
def metric_timeline():
    fig, axes = plt.subplots(2, 1, figsize=(9, 3.3), dpi=200, sharex=True)
    rows = [("官方任務成功率：20 秒內任一時刻符合條件（x、y 各 ≤ 2 cm、高度差 8～10 cm）即成功，並立即終止回合", "official"),
            ("第 14 秒堆疊成功率：不提前終止，以最後一筆位置紀錄判定（水平距離 ≤ 2 cm、高度差 8～10 cm）", "stack")]
    for ax, (title, kind) in zip(axes, rows):
        ax.set_xlim(0, 20.5); ax.set_ylim(0, 1)
        ax.axvspan(0, 9.2, color="#e8f0fb", lw=0)
        ax.text(4.6, 0.5, "夾取、搬運、下降", ha="center", va="center", fontsize=8, color=INK)
        ax.axvline(9.2, color=BLUE, lw=1.4)
        ax.text(9.3, 0.88, "首次符合官方條件（示例）" if kind == "official" else "首次符合判定條件（示例）",
                fontsize=7.5, color=BLUE, va="top")
        if kind == "official":
            ax.axvspan(9.2, 20, facecolor="none", edgecolor="#c0c6cc", hatch="////", lw=0)
            ax.text(14.6, 0.5, "回合已終止（之後的釋放與傾倒不影響結果）", ha="center", va="center", fontsize=8, color=INK2)
            ax.axvline(20, color=INK2, lw=1, ls="--"); ax.text(19.9, 0.12, "20 秒上限", ha="right", fontsize=7.5, color=INK2)
        else:
            ax.axvspan(9.2, 14, color="#fdf1dc", lw=0)
            ax.text(11.4, 0.42, "釋放、手臂離開\n（可能傾倒）", ha="center", va="center", fontsize=8, color=INK, linespacing=1.4)
            ax.axvline(13.75, color=ORANGE, lw=1.6)
            ax.text(14.15, 0.88, "← 最後一筆紀錄 13.75 秒（第 14 秒判定）", fontsize=7.5, color=ORANGE, va="top", ha="left",
                    bbox=dict(fc="white", ec="none", pad=1))
            ax.axvline(14, color=INK2, lw=0.8, ls=":")
            ax.axvspan(14, 20, facecolor="none", edgecolor="#c0c6cc", hatch="////", lw=0)
            ax.text(17, 0.35, "14 秒：評估結束", ha="center", va="center", fontsize=8, color=INK2)
        ax.set_yticks([]); ax.set_title(title, fontsize=8.8, color=INK, loc="left")
        style(ax, grid=None); ax.spines["left"].set_visible(False)
    axes[1].set_xlabel("回合時間（秒，概念示意）", fontsize=8, color=INK2)
    save(fig, "fig07_evaluation_timeline.png")


# ---------------------------------------------------------------- 9. 三種位置對準策略（俯視示意）
def align_geometry(titles=None, notes=None, fname="align_geometry.png"):
    from matplotlib.patches import Circle, Rectangle
    PINK = "#d6336c"
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), dpi=200)
    titles = titles or ["(a) 夾取前位置對準（4.3）", "(b) 釋放前位置對準（4.5）", "(c) 杯體中心偏差補償（6.4）"]
    notes = notes or ["夾爪中心對準藍杯中心\n（偏差 ≤ 8 mm）才下降夾取",
             "夾爪中心對準粉杯中心（≤ 8 mm）；\n藍杯在夾爪中的偏差 Δp 未處理\n（釋放偏差觀測範圍 0.7～1.5 cm）",
             "夾爪目標改為 $p_{\\mathrm{pink}}-\\Delta p$，\n使藍杯中心對準粉杯中心\n（偏差 ≤ 4 mm）才下降"]
    for ax, t, note, i in zip(axes, titles, notes, range(3)):
        ax.set_xlim(-3, 3); ax.set_ylim(-3.9, 3); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(t, fontsize=10, color=INK)
        if i == 0:
            blue, grip = (0, 0), (0, 0)
        else:
            ax.add_patch(Circle((0, 0), 1.6, fc=matplotlib.colors.to_rgba(PINK, 0.07), ec=PINK, lw=1.6))
            ax.plot(0, 0, marker="+", color=PINK, ms=12, mew=1.8, zorder=5)
            blue = (0.6, 0.3) if i == 1 else (0, 0)
            grip = (0, 0) if i == 1 else (-0.6, -0.3)
        ax.add_patch(Circle(blue, 1.6, fc=matplotlib.colors.to_rgba(BLUE, 0.07), ec=BLUE, lw=1.6, ls="--"))
        ax.plot(*blue, marker="x", color=BLUE, ms=9, mew=1.8, zorder=5)
        for dy in (-1.75, 1.75):  # two fingers on either side of the gripper centre
            ax.add_patch(Rectangle((grip[0] - 0.35, grip[1] + dy - 0.18), 0.7, 0.36, fc="#8c959f", ec="none"))
        ax.plot([grip[0], grip[0]], [grip[1] - 1.57, grip[1] + 1.57], color="#8c959f", lw=0.8, ls=":")
        ax.plot(*grip, marker="o", color=INK, ms=4.5, zorder=6)
        if i == 1:
            ax.annotate("", xy=blue, xytext=grip, arrowprops=dict(arrowstyle="-|>", color="#9a6700", lw=1.3))
            ax.text(0.75, 0.45, "Δp", fontsize=10, color="#9a6700")
        if i == 2:
            ax.annotate("", xy=grip, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="#1a7f37", lw=1.3))
            ax.text(-1.25, -0.25, "−Δp", fontsize=10, color="#1a7f37")
        ax.text(0, -2.45, note, ha="center", va="top", fontsize=8.3, color=INK, linespacing=1.45)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0], [0], marker="o", ls="", color=INK, ms=4.5, label="夾爪中心"),
                        Line2D([0], [0], marker="x", ls="", color=BLUE, ms=8, mew=1.8, label="藍杯中心（虛線輪廓）"),
                        Line2D([0], [0], marker="+", ls="", color=PINK, ms=10, mew=1.8, label="粉杯中心（實線輪廓）"),
                        Line2D([0], [0], color="#9a6700", lw=1.3, label="$\\Delta p = p_{\\mathrm{blue}} - p_{\\mathrm{gripper}}$")],
               loc="lower center", ncol=4, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.05))
    save(fig, fname)


# ---------------------------------------------------------------- 10. 任務環境（實際模擬畫面＋標註）
def env_overview():
    import matplotlib.image as mpimg
    d = "report/rollout_frames/stable_rel2_80k_s42/ep000"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), dpi=200)
    panels = [("front_0000.png", "(a) 正面相機",
               [("Franka Panda 機械手臂", (372, 175), (470, 70)), ("粉杯", (253, 278), (120, 215)),
                ("藍杯（夾取目標）", (271, 287), (150, 360)), ("桌面（工作區域）", (330, 380), (380, 440))]),
              ("wrist_0000.png", "(b) 腕部相機",
               [("藍杯", (243, 172), (110, 80)), ("粉杯", (357, 155), (470, 70)), ("夾爪手指", (140, 372), (60, 300)),
                ("夾爪手指", (490, 372), (520, 300))])]
    for ax, (fn, title, labels) in zip(axes, panels):
        ax.imshow(mpimg.imread(f"{d}/{fn}")); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        if fn.startswith("front"):  # 局部放大杯體區域
            from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
            img = mpimg.imread(f"{d}/{fn}")
            ins = inset_axes(ax, width="36%", height="36%", loc="upper left", borderpad=0.6)
            ins.imshow(img); ins.set_xlim(215, 315); ins.set_ylim(320, 245)
            ins.set_xticks([]); ins.set_yticks([])
            for sp in ins.spines.values():
                sp.set_color(INK2)
            mark_inset(ax, ins, loc1=1, loc2=3, fc="none", ec=INK2, lw=0.7)
        for text, xy, xyt in labels:
            ax.annotate(text, xy=xy, xytext=xyt, fontsize=8, color=INK,
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#8c959f", lw=0.6, alpha=0.92),
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, shrinkA=0, shrinkB=2))
    save(fig, "env_overview.png")


# ---------------------------------------------------------------- 11. 最終提交模型第 14 秒的結果分類
def final_breakdown():
    """第 14 秒的結果分類：緩降放置模型（最終提交）與杯體對準模型，各 5 組評估種子共 500 回合。"""
    def good(r):
        return math.hypot(r[1], r[2]) <= 0.02 and 0.08 <= r[3] <= 0.10

    def count(dirs):
        c = dict(ok=0, low=0, other=0, never=0)
        for d in dirs:
            for e in sorted(glob.glob(d + "/ep*")):
                L = [list(map(float, l.split())) for l in open(e + "/rel.txt")]
                if good(L[-1]):
                    c["ok"] += 1
                elif any(good(r) for r in L):
                    c["low" if L[-1][3] < 0.03 else "other"] += 1
                else:
                    c["never"] += 1
        return c
    rel2 = count(["report/rollout_frames/stable_rel2_80k_s42", "report/rollout_frames/stable_rel2_80k_s7"] +
                 [f"report/rollout_frames/seeds/stable_rel2_80k_s{k}" for k in (1, 2, 3)])
    slow = count([f"report/rollout_frames/seeds/stable_slow80k_s{k}" for k in (42, 7, 1, 2, 3)])
    keys = [("ok", "第 14 秒仍符合成功條件"), ("low", "曾符合條件，但第 14 秒時\n兩杯高度差小於 3 cm"),
            ("other", "曾符合條件，但第 14 秒時\n位於其他位置"), ("never", "取樣紀錄中\n未曾觀察到符合條件")]
    models = [("緩降放置模型（最終提交）", slow, YELLOW), ("杯體對準模型", rel2, ORANGE)]
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=200)
    h = 0.36
    for j, (name, c, col) in enumerate(models):
        n = sum(c.values())
        for i, (k, _) in enumerate(keys):
            y = i + (j - 0.5) * (h + 0.04)
            ax.barh(y, c[k], color=col, height=h, label=name if i == 0 else None)
            ax.text(c[k] + 4, y, f"{c[k]}（{100 * c[k] / n:.1f}%）", va="center", fontsize=8.5, color=INK)
    style(ax, grid="x")
    ax.set_yticks(range(len(keys))); ax.set_yticklabels([k[1] for k in keys], fontsize=9.5, color=INK)
    ax.invert_yaxis(); ax.set_xlim(0, 480)
    ax.set_xlabel("回合數", fontsize=9, color=INK2)
    ax.set_title("第 14 秒的評估結果（8 萬步、每 100 步重新預測；各 5 組評估種子，共 500 回合）",
                 fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.tick_params(axis="y", length=0)
    save(fig, "stacking_outcome_breakdown.png")
    print("slow", slow, "rel2", rel2)


if __name__ == "__main__" and "--new" in sys.argv:  # new README (2026-12-23): no dataset codes
    RELEASE_TITLE = "原地釋放模型"
    release_scatter("new_release_scatter.png")
    TRADE_NAMES[:] = ["基本示範模型", "原地釋放模型", "杯體對準模型", "緩降放置模型"]
    final_breakdown()
    tradeoff_scatter("new_tradeoff_scatter.png")
    loss_vs_success_new()
    aug_split("image_augmentation_results.png", [("位置寬、光照窄", "abl_WN", "abl_WN_aug"), ("位置寬、光照寬", "abl_WW", "abl_WW_aug")])
    aug_split("action_execution_results.png", [("基本示範模型\n（6 萬步）", "final60k", "final60k_h50"),
                                  ("基本示範模型\n（8 萬步）", "final80k", "final80k_h50"),
                                  ("原地釋放模型\n（8 萬步）", "rel80k", "rel80k_h50"),
                                  ("杯體對準模型\n（8 萬步）", "rel2_80k", "rel2_80k_h50")],
              ("每 100 步重新預測（預設）", "每 50 步重新預測"), width=12)
    align_geometry(["(a) 夾取前對準（三種策略皆有）", "(b) 放杯前對準：基本示範、原地釋放", "(c) 放杯前對準：杯體對準"],
                   ["夾爪中心對準藍杯中心\n（偏差 ≤ 8 mm）才下降夾取",
                    "夾爪中心對準粉杯中心（≤ 8 mm）；\n藍杯在夾爪中的偏差 Δp 未處理\n（示範程式的釋放偏差 0.74～1.48 cm）",
                    "夾爪目標改為 $p_{\\mathrm{pink}}-\\Delta p$，\n使藍杯中心對準粉杯中心\n（偏差 ≤ 4 mm）才下降"],
                   "ch2_align_geometry.png")
elif __name__ == "__main__":
    flow_loop(); h50_timeline(); abl_interaction(); loss_vs_success(); tradeoff_scatter(); release_scatter()
    aug_split(); metric_timeline(); align_geometry(); env_overview(); final_breakdown()
