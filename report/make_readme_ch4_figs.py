"""Chapter-4 figures for README_zh.md (2026-12-22 revision), new dataset names.

Usage (from the repo root): PYTHONPATH=report .venv/bin/python report/make_readme_ch4_figs.py
Writes report/figures/zh/ (ch4_*.png, plus fig09, the name shared with report/report_zh.md):
  ch4_interaction.png   experiment 2: cup-position range x lighting range (5 eval seeds)
  fig09_training_steps.png  official and 14-s success vs training step (seed 42); checkpoints still
                        being evaluated (logs/seeds/queue.txt) are simply absent until they finish
"""
import sys
from pathlib import Path

sys.argv = sys.argv[:1]          # make_exp_figs reads its language from argv
import matplotlib.pyplot as plt  # noqa: E402

import make_exp_figs as ef       # noqa: E402
import make_review_figs as vf    # noqa: E402

OUT = Path("report/figures/zh")
BLUE, ORANGE, INK, INK2 = vf.BLUE, vf.ORANGE, vf.INK, vf.INK2


def interaction():
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), dpi=200, sharey=True)
    for ax, metric, title in [(axes[0], "official", "(a) 官方任務成功率"), (axes[1], "stable", "(b) 第 14 秒堆疊成功率")]:
        for light, color, keys in [("光照窄", BLUE, ("abl_NN", "abl_WN")), ("光照寬", ORANGE, ("abl_NW", "abl_WW"))]:
            ys = [vf.m(k, metric)[0] for k in keys]; es = [vf.m(k, metric)[1] for k in keys]
            ax.errorbar([0, 1], ys, yerr=es, color=color, lw=2, marker="o" if light == "光照窄" else "s",
                        ms=6, mec="white", mew=1.2, capsize=3, elinewidth=1)
            ax.annotate(f"{light} {ys[1]:.1f}%", (1, ys[1]), textcoords="offset points",
                        xytext=(8, 6 if light == "光照寬" else -10), fontsize=8.5, color=INK)
            ax.annotate(f"{ys[0]:.1f}%", (0, ys[0]), textcoords="offset points",
                        xytext=(-34, 8 if light == "光照窄" else -4), fontsize=8.5, color=color)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["位置窄", "位置寬"], fontsize=9)
        ax.set_xlabel("杯體位置的取樣範圍", fontsize=8.5, color=INK2)
        ax.set_xlim(-0.45, 1.8); ax.set_ylim(0, 100)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        vf.style(ax)
    axes[0].set_ylabel("成功率（%）", fontsize=8.5, color=INK2)
    vf.save(fig, "ch4_interaction.png")


def seed42():
    """(metric, key) -> % at seed 42 from logs/seeds/results.tsv and logs/seeds/known.tsv."""
    out = {}
    for f in ("logs/seeds/known.tsv", "logs/seeds/results.tsv"):
        for line in Path(f).read_text().splitlines():
            p = line.split()
            if len(p) == 4 and p[2] == "42":
                out[(p[0], p[1])] = float(p[3])
    return out


def step_data():
    s = seed42()
    off = {"final": {}, "rel2": {}}
    stab = {"final": {}, "rel2": {}}
    for k in (20, 40, 60, 80, 100, 120):
        v = ef.OFF.get(f"final_{k:03d}000")
        if v is not None:
            off["final"][k] = v
        v = s.get(("stable", f"final{k}k")) if k != 60 else s.get(("stable", "final60k"))
        if v is not None:
            stab["final"][k] = v
    for k in range(10, 90, 10):
        v = ef.OFF.get(f"rel2_{k:03d}000") if k != 80 else s.get(("official", "rel2_80k"))
        v = v if v is not None else s.get(("official", f"rel2_{k}k"))
        if v is not None:
            off["rel2"][k] = v
        v = s.get(("stable", f"rel2_{k}k"))
        if v is not None:
            stab["rel2"][k] = v
    return off, stab


def step_curve():
    off, stab = step_data()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=200, sharey=True)
    names = {"final": ("基本示範模型", BLUE), "rel2": ("杯體對準模型", ORANGE)}
    for ax, data, title in [(axes[0], off, "(a) 官方任務成功率"), (axes[1], stab, "(b) 第 14 秒堆疊成功率")]:
        for key, (label, color) in names.items():
            xs = sorted(data[key]); ys = [data[key][x] for x in xs]
            if not xs:
                continue
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=5, markeredgecolor="white", markeredgewidth=1.5,
                    label=label)
            other = data["rel2" if key == "final" else "final"]
            for i, (x, y) in enumerate(zip(xs, ys)):
                # Higher of the two models at the same step is labelled above, the lower one below; a step only
                # one model has is labelled above a local peak and below a dip; values near 0 go above.
                # On the dotted lines (6萬, 8萬) the label moves sideways so that it does not sit on the line.
                if y < 10:
                    above = True
                elif x in other:
                    above = y >= other[x]
                else:
                    nb = [ys[j] for j in (i - 1, i + 1) if 0 <= j < len(ys)]
                    above = y >= sum(nb) / len(nb)
                side = x in (60, 80)
                xt = (-5 if above else 5) if side else 0
                ha = ("right" if above else "left") if side else "center"
                yt = 5 if above else -12
                # Labels that would sit on the other model's line move to the left of the point.
                fix = {("(a)", "final", 40): (-5, 4, "right"), ("(b)", "final", 20): (-6, -3, "right")}
                xt, yt, ha = fix.get((title[:3], key, x), (xt, yt, ha))
                ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(xt, yt),
                            ha=ha, fontsize=7, color=color)
        for x, color in ((60, BLUE), (80, ORANGE)):
            ax.axvline(x, color=color, lw=0.8, ls=":", alpha=0.8)
        ax.set_ylim(0, 108); ax.set_xlim(5, 125)
        ax.set_xticks([10, 20, 40, 60, 80, 100, 120]); ax.set_xticklabels(["1", "2", "4", "6", "8", "10", "12"])
        ax.set_xlabel("訓練步數（萬步）", fontsize=8.5, color=INK2)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        vf.style(ax)
    axes[0].set_ylabel("成功率（%）", fontsize=8.5, color=INK2)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.text(0.01, 0.01, "種子 42，各 100 回合；點線為第 4 章比較時使用的權重（基本示範 6 萬步、杯體對準 8 萬步）。",
             fontsize=8, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "fig09_training_steps.png")
    plt.close(fig)
    return off, stab


if __name__ == "__main__":
    interaction()
    off, stab = step_curve()
    print("official", off); print("stable", stab)
