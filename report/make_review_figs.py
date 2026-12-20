"""README_zh 第三輪修改新增的圖（中文）。

用法：.venv/bin/python report/make_review_figs.py
輸出到 report/figures/zh/：
  flow_loop.png            研究流程（評估回饋循環）
  h50_timeline.png         動作序列預測與執行方式（100 步 vs 50 步）
  abl_interaction.png      消融實驗：杯體位置 × 光照的交互作用圖
  loss_vs_success.png      最終訓練損失與官方任務成功率
  tradeoff_scatter.png     官方任務成功率 vs 第 14 秒堆疊成功率
  release_scatter.png      首次釋放時的水平偏差與傾斜角度（trace_rel 的 20 回合）
數據：report/seed_stats.json（5 個評估種子）、report/rollout_frames/trace_rel/ep*/trace.txt。
"""
import glob
import json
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
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=200)
    ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")
    steps = [  # (x, y, text)
        (2, 24, "蒐集示範資料\n（自動示範程式）"),
        (27, 24, "資料分布\n涵蓋程度評估"),
        (52, 24, "訓練 ACT 模型"),
        (77, 24, "評估\n官方任務成功率\n第 14 秒堆疊成功率"),
        (77, 3, "失敗案例與\n資料分布比對"),
        (27, 3, "補充示範資料\n或修改示範策略"),
    ]
    w, h = 21, 12
    for i, (x, y, t) in enumerate(steps):
        fc = "#fdf1dc" if i in (4, 5) else "#e8f0fb"
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5",
                                    fc=fc, ec="#8c959f", lw=0.9))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9, color=INK, linespacing=1.5)

    def arr(x0, y0, x1, y1, rad=0.0):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1, shrinkA=0, shrinkB=0,
                                    connectionstyle=f"arc3,rad={rad}"))
    arr(23.3, 30, 26.7, 30); arr(48.3, 30, 51.7, 30); arr(73.3, 30, 76.7, 30)
    arr(87.5, 23.7, 87.5, 15.3)
    arr(76.7, 9, 48.3, 9)
    arr(27, 9, 12.5, 23.7, rad=-0.3)
    ax.text(62.5, 11, "評估回饋", ha="center", fontsize=8.5, color="#9a6700")
    save(fig, "flow_loop.png")


# ---------------------------------------------------------------- 2. h50 時間軸
def h50_timeline():
    fig, axes = plt.subplots(2, 1, figsize=(9, 3.2), dpi=200, sharex=True)
    rows = [("每 100 步重新預測（預設）", 100), ("每 50 步重新預測（50 步）", 50)]
    for ax, (title, k) in zip(axes, rows):
        ax.set_xlim(-2, 201); ax.set_ylim(0, 1)
        for i, t0 in enumerate(range(0, 200, k)):
            y = 0.62 if i % 2 == 0 else 0.22
            ax.barh(y, k, left=t0, height=0.28, color=BLUE, alpha=0.85, edgecolor="white")
            if k < 100:
                ax.barh(y, 100 - k, left=t0 + k, height=0.28, color="none",
                        edgecolor="#9aa4ae", hatch="////", lw=0.6)
            ax.plot([t0, t0], [0.02, 0.98], color=ORANGE, lw=1.4)
            ax.text(t0 + 1.5, 0.92, "預測", fontsize=7, color=ORANGE, va="top")
        ax.set_yticks([]); ax.set_title(title, fontsize=9, color=INK, loc="left")
        style(ax, grid=None); ax.spines["left"].set_visible(False)
    axes[1].set_xlabel("控制步（60 Hz；100 步約 1.67 秒，50 步約 0.83 秒）", fontsize=8, color=INK2)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    axes[0].legend(handles=[Patch(color=BLUE, alpha=0.85, label="實際執行的預測動作"),
                            Patch(facecolor="none", edgecolor="#9aa4ae", hatch="////", label="已預測但捨棄的動作"),
                            Line2D([0], [0], color=ORANGE, lw=1.4, label="取得新觀測並預測 100 步")],
                   fontsize=7.5, frameon=False, loc="upper right", ncol=3, bbox_to_anchor=(1.0, 1.42))
    save(fig, "h50_timeline.png")


# ---------------------------------------------------------------- 3. 消融交互作用圖
def abl_interaction():
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), dpi=200, sharey=True)
    for ax, metric, title in [(axes[0], "official", OFFICIAL), (axes[1], "stable", STACK)]:
        for light, color, keys in [("光照窄", BLUE, ("abl_NN", "abl_WN")), ("光照寬", ORANGE, ("abl_NW", "abl_WW"))]:
            ys = [m(k, metric)[0] for k in keys]; es = [m(k, metric)[1] for k in keys]
            ax.errorbar([0, 1], ys, yerr=es, color=color, lw=2, marker="o" if light == "光照窄" else "s",
                        ms=6, mec="white", mew=1.2, capsize=3, elinewidth=1)
            ax.annotate(f"{light} {ys[1]:.1f}%", (1, ys[1]), textcoords="offset points",
                        xytext=(8, 6 if light == "光照寬" else -10), fontsize=8, color=INK)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["杯體位置窄", "杯體位置寬"], fontsize=8.5)
        ax.set_xlim(-0.25, 1.55); ax.set_ylim(0, 100)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        style(ax)
    axes[0].set_ylabel("成功率（%）", fontsize=8.5, color=INK2)
    save(fig, "abl_interaction.png")


# ---------------------------------------------------------------- 4. 訓練損失 vs 成功率
def loss_vs_success():
    pts = [("基準 E1", 0.035, 2, BLUE), ("分布補強 E2", 0.040, 81, BLUE), ("等量對照 E3", 0.037, 4, BLUE),
           ("NN、NW", 0.038, SEED["abl_NN"]["official"]["mean"], AQUA),
           ("WN", 0.040, SEED["abl_WN"]["official"]["mean"], AQUA), ("WW", 0.039, SEED["abl_WW"]["official"]["mean"], AQUA),
           ("完整補強 12 萬步", 0.035, 94, ORANGE), ("杯體對準 8 萬步", 0.038, 100, ORANGE)]
    off = {"基準 E1": (-6, 6), "等量對照 E3": (-28, 8), "NN、NW": (6, 6),
           "分布補強 E2": (6, -10), "WN": (-22, 4), "WW": (6, 2), "完整補強 12 萬步": (6, -10), "杯體對準 8 萬步": (6, 0)}
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    for name, x, y, c in pts:
        ax.scatter(x, y, s=46, color=c, edgecolor="white", lw=1.2, zorder=3)
        ax.annotate(name, (x, y), textcoords="offset points", xytext=off[name], fontsize=7.5, color=INK)
    ax.set_xlim(0.0335, 0.0415); ax.set_ylim(-5, 108)
    ax.set_xlabel("最終訓練損失", fontsize=8.5, color=INK2); ax.set_ylabel(OFFICIAL + "（%）", fontsize=8.5, color=INK2)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0], [0], marker="o", ls="", color=c, label=l, ms=6) for c, l in
                       [(BLUE, "第一階段（4 萬步）"), (AQUA, "消融實驗（4 萬步）"), (ORANGE, "第二階段")]],
              fontsize=7.5, frameon=False, loc="center right")
    style(ax, grid="both")
    save(fig, "loss_vs_success.png")


# ---------------------------------------------------------------- 5. 雙指標權衡散點圖
def tradeoff_scatter():
    cfg = [("final60k", "完整補強模型", BLUE, "o"), ("final60k_h50", "完整補強模型（50 步）", BLUE, "^"),
           ("rel80k", "釋放策略模型", AQUA, "o"), ("rel80k_h50", "釋放策略模型（50 步）", AQUA, "^"),
           ("rel2_80k", "杯體對準模型（最終提交）", ORANGE, "o"), ("rel2_80k_h50", "杯體對準模型（50 步）", ORANGE, "^")]
    off = {"final60k": (-10, -14), "final60k_h50": (-118, 4), "rel80k": (8, -4), "rel80k_h50": (8, -12),
           "rel2_80k": (-70, -16), "rel2_80k_h50": (8, 8)}
    fig, ax = plt.subplots(figsize=(6.6, 4.0), dpi=200)
    for k, name, c, mk in cfg:
        (x, xe), (y, ye) = m(k, "official"), m(k, "stable")
        ax.errorbar(x, y, xerr=xe, yerr=ye, color=c, marker=mk, ms=8, mec="white", mew=1.2,
                    elinewidth=0.9, capsize=2.5, ls="none", zorder=3)
        ax.annotate(name, (x, y), textcoords="offset points", xytext=off[k], fontsize=7.5, color=INK)
    ax.set_xlim(90, 101.5); ax.set_ylim(30, 75)
    ax.set_xlabel(OFFICIAL + "（%）", fontsize=8.5, color=INK2); ax.set_ylabel(STACK + "（%）", fontsize=8.5, color=INK2)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0], [0], marker="o", ls="", color=INK2, label="每 100 步重新預測", ms=6),
                       Line2D([0], [0], marker="^", ls="", color=INK2, label="每 50 步重新預測", ms=6)],
              fontsize=7.5, frameon=False, loc="lower left")
    style(ax, grid="both")
    save(fig, "tradeoff_scatter.png")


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


def release_scatter():
    rows = release_rows()
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=200)
    for xy, tilt, ok, flips in rows:
        if ok:
            ax.scatter(xy, tilt, s=48, color=BLUE, edgecolor="white", lw=1.2, zorder=3)
        else:
            ax.scatter(xy, tilt, s=56, color=ORANGE, marker="X", edgecolor="white", lw=0.8, zorder=3)
            if flips > 2:
                ax.scatter(xy, tilt, s=190, facecolor="none", edgecolor=INK2, lw=0.9, zorder=2)
    ax.axvline(1.2, color=INK2, lw=0.8, ls="--")
    ax.text(1.23, 7.9, "1.2 cm", fontsize=7.5, color=INK2)
    ax.set_xlabel("首次釋放時兩杯的水平偏差（cm）", fontsize=8.5, color=INK2)
    ax.set_ylabel("首次釋放時藍杯的傾斜角度（°）", fontsize=8.5, color=INK2)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0], [0], marker="o", ls="", color=BLUE, label="第 14 秒仍維持堆疊", ms=7),
                       Line2D([0], [0], marker="X", ls="", color=ORANGE, label="第 14 秒未維持堆疊", ms=7),
                       Line2D([0], [0], marker="o", ls="", mfc="none", mec=INK2, label="夾爪反覆開合", ms=10)],
              fontsize=7.5, frameon=False, loc="lower right")
    ax.set_xlim(0, 2.5); ax.set_ylim(2.5, 8.5)
    style(ax, grid="both")
    save(fig, "release_scatter.png")
    ok = [r for r in rows if r[2]]; bad = [r for r in rows if not r[2]]
    print(f"stacked {len(ok)}: xy {sum(r[0] for r in ok)/len(ok):.2f} cm, tilt {sum(r[1] for r in ok)/len(ok):.1f}")
    print(f"toppled {len(bad)}: xy {sum(r[0] for r in bad)/len(bad):.2f} cm, tilt {sum(r[1] for r in bad)/len(bad):.1f}, "
          f"repeated gripper {sum(r[3] > 2 for r in bad)}")


if __name__ == "__main__":
    flow_loop(); h50_timeline(); abl_interaction(); loss_vs_success(); tradeoff_scatter(); release_scatter()
