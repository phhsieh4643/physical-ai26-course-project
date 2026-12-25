"""English, compact versions of the report figures (report/report_zh.md, Fig. 2 and 6-14; list in
report/Table_and Figure_list.md). Same data as the Chinese README figures; layouts follow the
"圖片重繪與版面精簡建議" table of that list.

Usage (from the repo root): PYTHONPATH=report .venv/bin/python report/make_report_en_figs.py [fig ...]
  fig: 2 6 7 8 9 10 11 12 13 14 (default: all)
Writes report/figures/en/<same file name as report/figures/zh/>.png. Fig. 7 now shows the four
distribution-ablation datasets only (cup_final's coverage stays in Table XI).
"""
import json
import math
import re
import sys
from pathlib import Path

ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]          # make_exp_figs (imported below) reads its language from argv
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.cm as cm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

import make_exp_figs as ef  # noqa: E402
import make_readme_ch4_figs as c4  # noqa: E402
import make_readme_ch6_figs as c6  # noqa: E402
import make_readme_figs as rf  # noqa: E402
from fixed_split import LIGHT, LIGHT_MIN, LIGHT_N, POSE, POSE_MIN, POSE_N  # noqa: E402

plt.rcParams.update({"font.family": "Liberation Sans", "axes.unicode_minus": True, "font.size": 8})
OUT = Path("report/figures/en")
INK, INK2, GRID = rf.INK, rf.INK2, rf.GRID
BLUE, ORANGE, AQUA, YELLOW = ef.BLUE, ef.ORANGE, ef.AQUA, ef.YELLOW
BLUE_CUP, PINK_CUP, GOOD, BAD, COVER = rf.BLUE_CUP, rf.PINK_CUP, "#078a1c", rf.BAD, rf.COVER
OFFICIAL, STACK = "Official success", "14-s stacking success"


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c8c8c8")
    ax.tick_params(colors=INK2, labelsize=7.5, length=2.5)
    if grid:
        ax.grid(True, axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name, tight=True):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight" if tight else None, pad_inches=0.03, facecolor="white")
    plt.close(fig)
    print("saved", OUT / name)


def lim(r, pad):
    return r[0] - pad, r[1] + pad


# ---------------------------------------------------------------- Fig. 6: eval episodes over the training data
def fig6():
    models = [("cup_v1 (151 demos)", "cup_v1", "20261215-155055"),
              ("cup_final (1,189 demos)", "cup_final", "20261216-090251")]
    rows = [("blue_cup", "Blue cup position"), ("pink_cup", "Pink cup position"), ("light", "Lighting")]
    fig, axes = plt.subplots(3, 2, figsize=(5.0, 6.9))
    for c, (label, ds, ts) in enumerate(models):
        d = rf.load(ds)
        eps = [e for e in (json.loads(l) for l in open(f"outputs/rollout/{ts}.jsonl")) if e.get("type") == "episode"]
        ok = np.array([e["status"] == "succeeded" for e in eps])
        for r, (key, rlab) in enumerate(rows):
            ax = axes[r, c]
            if key == "light":
                (xr, yr), n, m = LIGHT, LIGHT_N, LIGHT_MIN
                ev = np.array([e["factors"]["lighting"]["rect_light"] for e in eps])
                ax.set_xlim(*lim(xr, 300)); ax.set_ylim(*lim(yr, 200))
            else:
                (xr, yr), n, m = POSE[key], POSE_N, POSE_MIN
                ev = np.array([e["factors"]["object_position"][key][:2] for e in eps])
                ax.set_xlim(*lim(xr, 0.01)); ax.set_ylim(*lim(yr, 0.01)); ax.set_aspect("equal")
            cnt = rf.counts(d, key)
            rf.grid(ax, xr, yr, n, cnt, m)
            ax.scatter(d[key][:, 0], d[key][:, 1], s=2, color="#b0b0b0", alpha=0.35, lw=0, zorder=1)
            ax.scatter(ev[ok, 0], ev[ok, 1], s=16, marker="o", facecolor=GOOD, edgecolor="white", lw=0.5, zorder=4)
            ax.scatter(ev[~ok, 0], ev[~ok, 1], s=18, marker="x", color=BAD, lw=1.1, zorder=5)
            cov = sum(1 for v in cnt.values() if v >= m)
            ax.text(0.0, 1.02, f"covered cells {cov}/{n * n}", transform=ax.transAxes, fontsize=7.5, color=INK2)
            if r == 0:
                ax.set_title(f"{label}\nofficial success {ok.sum()}/100", fontsize=9, color=INK, pad=14, linespacing=1.3)
            if c == 0:
                ax.set_ylabel(f"{rlab}\n" + ("color temp. (K)" if key == "light" else "y (m)"), fontsize=8, color=INK)
            ax.set_xlabel("intensity" if key == "light" else "x (m)", fontsize=7.5, color=INK2, labelpad=1)
            if key == "light":
                ax.set_xticks([3000, 5000, 7000])
            if c == 1:
                ax.set_yticklabels([])
            style(ax, grid=None)
    handles = [plt.Line2D([], [], marker="o", ls="", markerfacecolor=GOOD, markeredgecolor="white", markersize=6, label="Success"),
               plt.Line2D([], [], marker="x", ls="", color=BAD, markersize=6, mew=1.2, label="Failure"),
               plt.Line2D([], [], marker="o", ls="", color="#b0b0b0", markersize=3.5, label="Training demo"),
               Rectangle((0, 0), 1, 1, facecolor=COVER, edgecolor="#bbbbbb", label="Covered cell")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7.5, handletextpad=0.3,
               columnspacing=1.2, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.025, 1, 1), h_pad=1.2, w_pad=0.8)
    save(fig, "ch2_eval_start_vs_basic.png")


# ---------------------------------------------------------------- Fig. 7: demos per cell, four ablation datasets
def fig7():
    sets = [("cup_abl_NN", "Position N, lighting N"), ("cup_abl_NW", "Position N, lighting W"),
            ("cup_abl_WN", "Position W, lighting N"), ("cup_abl_WW", "Position W, lighting W")]
    keys = [("blue_cup", "Blue cup position", "≥ 3"), ("pink_cup", "Pink cup position", "≥ 3"), ("light", "Lighting", "≥ 5")]
    data = {n: rf.load(n) for n, _ in sets}
    greens = LinearSegmentedColormap.from_list("g", ["#d6f0db", "#1a7f37"])
    vmax = {k: max(max(rf.counts(data[n], k).values()) for n, _ in sets) for k, _, _ in keys}
    fig, axes = plt.subplots(3, 4, figsize=(7.0, 5.5))
    for c, (name, head) in enumerate(sets):
        for r, (key, rlab, thr) in enumerate(keys):
            ax = axes[r, c]
            n = LIGHT_N if key == "light" else POSE_N
            m = LIGHT_MIN if key == "light" else POSE_MIN
            cnt = rf.counts(data[name], key)
            norm = Normalize(m, vmax[key])
            for i in range(n):
                for j in range(n):
                    v = cnt.get((i, j), 0)
                    fc = "#f1f1f1" if v == 0 else ("#fbd9b6" if v < m else greens(norm(v)))
                    ax.add_patch(Rectangle((i, j), 1, 1, fc=fc, ec="white", lw=1.5))
                    tc = "white" if v >= m and norm(v) > 0.55 else INK
                    ax.text(i + 0.5, j + 0.5, str(v), ha="center", va="center", fontsize=7 if n == 4 else 7.5, color=tc)
            ax.set_xlim(0, n); ax.set_ylim(0, n); ax.set_aspect("equal")
            (xr, yr) = LIGHT if key == "light" else POSE[key]
            fx = (lambda v: f"{v / 1000:g}k") if key == "light" else (lambda v: f"{v:.2f}")
            ax.set_xticks([0, n]); ax.set_xticklabels([fx(xr[0]), fx(xr[1])], fontsize=6.5, color=INK2)
            ax.set_yticks([0, n] if c == 0 else []); ax.set_yticklabels([fx(yr[0]), fx(yr[1])] if c == 0 else [], fontsize=6.5, color=INK2)
            ax.tick_params(length=2, pad=1.5)
            for sp in ax.spines.values():
                sp.set_visible(False)
            cov = sum(1 for v in cnt.values() if v >= m)
            ax.set_title(f"{cov}/{n * n} covered", fontsize=7.5, color=INK, pad=2.5)
            if r == 0:
                ax.text(0.5, 1.2, f"{name}\n{head}", transform=ax.transAxes, ha="center", va="bottom", fontsize=8,
                        color=INK, linespacing=1.3)
            if c == 0:
                ax.set_ylabel(f"{rlab} ({thr})\n" + ("color temp. (K)" if key == "light" else "y (m)"), fontsize=7.5,
                              color=INK, labelpad=1)
            ax.set_xlabel("intensity" if key == "light" else "x (m)", fontsize=6.5, color=INK2, labelpad=0)
    fig.subplots_adjust(left=0.12, right=0.99, top=0.88, bottom=0.11, wspace=0.12, hspace=0.42)
    handles = [Rectangle((0, 0), 1, 1, fc="#f1f1f1", label="0 demos"),
               Rectangle((0, 0), 1, 1, fc="#fbd9b6", label="Below threshold"),
               Rectangle((0, 0), 1, 1, fc="#5fb072", label="Covered (shade = count)")]
    fig.legend(handles=handles, loc="lower left", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.11, 0.0),
               handlelength=1.2, columnspacing=1.2)
    for r, (key, _, _) in enumerate(keys):  # one color scale per row (same quantity), at the right of the row
        m = LIGHT_MIN if key == "light" else POSE_MIN
        p = axes[r, -1].get_position()
        cax = fig.add_axes([0.62 + 0.125 * r, 0.025, 0.1, 0.013])
        cb = fig.colorbar(cm.ScalarMappable(norm=Normalize(m, vmax[key]), cmap=greens), cax=cax, orientation="horizontal")
        cb.set_ticks([m, vmax[key]]); cb.ax.tick_params(labelsize=6, colors=INK2, length=1.5, pad=1)
        cb.outline.set_visible(False)
        cb.ax.set_title(["blue cup", "pink cup", "lighting"][r], fontsize=6.5, color=INK2, pad=1.5)
    save(fig, "ch2_coverage_all.png")


# ---------------------------------------------------------------- Fig. 8: when each metric is judged
def fig8():
    fig, ax = plt.subplots(figsize=(7.0, 1.85))
    ax.set_xlim(0, 20.4); ax.set_ylim(-0.1, 2.45); ax.axis("off")
    lanes = [(1.45, "Official success"), (0.35, "14-s stacking success")]
    for y, name in lanes:
        ax.text(-0.15, y + 0.33, name, ha="right", va="center", fontsize=8, color=INK, weight="bold")
        ax.add_patch(Rectangle((0, y), 9.2, 0.66, fc="#e8f0fb", ec="none"))
        ax.text(4.6, y + 0.33, "grasp, carry, lower", ha="center", va="center", fontsize=7.5, color=INK)
    # official lane: ends at the first time the condition holds
    y = 1.45
    ax.add_patch(Rectangle((9.2, y), 10.8, 0.66, fc="none", ec="#c0c6cc", hatch="////", lw=0))
    ax.text(14.6, y + 0.33, "episode already ended: release and toppling are not seen", ha="center", va="center",
            fontsize=7.2, color=INK2, bbox=dict(fc="white", ec="none", pad=1))
    # 14-s lane: release, then judged at the last record
    y = 0.35
    ax.add_patch(Rectangle((9.2, y), 4.8, 0.66, fc="#fdf1dc", ec="none"))
    ax.text(11.6, y + 0.33, "release, retract\n(may topple)", ha="center", va="center", fontsize=7.2, color=INK, linespacing=1.2)
    ax.add_patch(Rectangle((14, y), 6, 0.66, fc="none", ec="#c0c6cc", hatch="////", lw=0))
    ax.text(17, y + 0.33, "evaluation ends at 14 s", ha="center", va="center", fontsize=7.2, color=INK2, bbox=dict(fc="white", ec="none", pad=1))
    ax.plot([9.2, 9.2], [0.2, 2.36], color=BLUE, lw=1.3)
    ax.text(9.3, 2.14, "first time the condition holds (example)", fontsize=7.2, color=BLUE, va="bottom")
    ax.plot([13.75, 13.75], [0.25, 1.06], color=ORANGE, lw=1.6)
    ax.text(13.75, 0.14, "judged at the last record, 13.75 s", fontsize=7.2, color=ORANGE, ha="center", va="top")
    ax.plot([20, 20], [1.4, 2.36], color=INK2, lw=0.9, ls="--")
    ax.text(19.9, 2.14, "20-s limit", fontsize=7.2, color=INK2, ha="right", va="bottom")
    for t in (0, 5, 10, 15, 20):
        ax.text(t, -0.08, f"{t} s", ha="center", va="top", fontsize=6.8, color=INK2)
    save(fig, "metric_timeline.png")


# ---------------------------------------------------------------- Fig. 9: ACT training loss
def fig9():
    panels = [
        ("(a) Demonstration strategy", [("final", BLUE, "cup_final", "-"), ("rel", AQUA, "cup_rel", "-"),
                                         ("act_cup_rel2", ORANGE, "cup_rel2", "-"), ("slow", YELLOW, "cup_slow", "-")]),
        ("(b) Sampling range (no augmentation)", [(f"act_abl_{k}", c, f"cup_abl_{k}", "-") for k, c in
                                                  (("NN", BLUE), ("NW", ORANGE), ("WN", AQUA), ("WW", YELLOW))]),
        ("(c) Image augmentation (dashed = on)", [("act_abl_WN", AQUA, "cup_abl_WN", "-"), ("act_abl_WN_aug", AQUA, "cup_abl_WN + aug", "--"),
                                                  ("act_abl_WW", YELLOW, "cup_abl_WW", "-"), ("act_abl_WW_aug", YELLOW, "cup_abl_WW + aug", "--")]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    for ax, (title, runs) in zip(axes, panels):
        for log, color, label, ls in runs:
            s, l = ef.parse_loss(f"logs/train_{log}.log")
            ax.plot(np.array(s) / 1000, l, color=color, lw=1.0, ls=ls, label=f"{label} ({l[-1]:.3f})")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_xlabel("training step (k)", fontsize=7.5, color=INK2, labelpad=1)
        ax.legend(frameon=False, fontsize=6.3, loc="upper right", handlelength=1.6, borderaxespad=0.2, labelspacing=0.3,
                  title="final loss in parentheses", title_fontsize=6.3)
        style(ax, grid="both")
        ax.tick_params(which="minor", colors="#c8c8c8")
    axes[0].set_ylabel("training loss (L1 + 10 × KL)", fontsize=7.5, color=INK2)
    fig.tight_layout(w_pad=0.6)
    save(fig, "new_loss.png")


# ---------------------------------------------------------------- Fig. 10: success vs training step (seed 42)
def fig10():
    off, stab = c4.step_data()
    models = [("final", "(a) Basic demonstrations (cup_final)", 60), ("rel2", "(b) Cup alignment (cup_rel2)", 80)]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    for ax, (key, title, used) in zip(axes, models):
        for data, color, label, mk in ((off, BLUE, OFFICIAL, "o"), (stab, ORANGE, STACK, "s")):
            xs = sorted(data[key]); ys = [data[key][x] for x in xs]
            ax.plot(xs, ys, color=color, lw=1.6, marker=mk, ms=4.5, mec="white", mew=1.0, label=label)
            other = stab[key] if data is off else off[key]
            for i, (x, y) in enumerate(zip(xs, ys)):
                above = y >= other.get(x, -1) or y < 8
                xt, yt, ha = 0, (4.5 if above else -10), "center"
                if x == used:                       # keep the label off the dotted line
                    xt, ha = -4, "right"
                elif not above and i and ys[i - 1] < y - 20:   # steep rise: the segment would cross a label below
                    xt, yt, ha = 5, -9, "left"
                ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(xt, yt),
                            ha=ha, fontsize=6.5, color=color)
        ax.axvline(used, color=INK2, lw=0.8, ls=":")
        ax.text(used - 1.5 if key == "rel2" else used + 1.5, 2, "checkpoint used in Sec. 4", fontsize=6.5, color=INK2,
                va="bottom", ha="right" if key == "rel2" else "left")
        ax.set_xlim(5, 125 if key == "final" else 85); ax.set_ylim(0, 112)
        ticks = [20, 40, 60, 80, 100, 120] if key == "final" else [10, 20, 30, 40, 50, 60, 70, 80]
        ax.set_xticks(ticks); ax.set_xticklabels([f"{t}k" for t in ticks])
        ax.set_xlabel("training step", fontsize=7.5, color=INK2, labelpad=1)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        style(ax)
    axes[0].set_ylabel("success rate (%), seed 42", fontsize=7.5, color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=1.0)
    save(fig, "ch4_step_curve.png")


# ---------------------------------------------------------------- Fig. 11: kept vs toppled (cup-alignment model)
def fig11():
    root = Path("report/rollout_frames/stable_rel2_80k_s42")
    crop = (150, 130, 390, 310)

    def rows_of(ep):
        return [list(map(float, l.split())) for l in (ep / "rel.txt").read_text().splitlines() if l.strip()]

    def good(r):
        return math.hypot(r[1], r[2]) <= 0.02 and 0.08 <= r[3] <= 0.10

    eps = sorted(root.glob("ep*"))   # same two episodes as the Chinese figure
    kept = next(e for e in eps if good(rows_of(e)[-1]))
    lost = next(e for e in eps if any(good(r) for r in rows_of(e)) and not good(rows_of(e)[-1]))
    cases = [(kept, f"(a) Still stacked at 14 s ({kept.name})"), (lost, f"(b) Stacked, then toppled ({lost.name})")]
    fig, axes = plt.subplots(2, 3, figsize=(5.6, 3.55))
    for r, (ep, name) in enumerate(cases):
        R = rows_of(ep)
        first = next(i for i, x in enumerate(R) if good(x))
        before = next(i for i, x in enumerate(R) if x[3] > 0.12 and math.hypot(x[1], x[2]) < 0.10)
        for c, (i, tag) in enumerate([(before, "before placing"), (first, "condition first met"), (len(R) - 1, "last record")]):
            step, dx, dy, dz = R[i]
            ax = axes[r, c]
            ax.imshow(Image.open(ep / f"front_{int(step):04d}.png").crop(crop))
            ax.set_xticks([]); ax.set_yticks([])
            ok = good(R[i])
            for sp in ax.spines.values():
                sp.set_color(BLUE if ok else "#c0c6cc"); sp.set_linewidth(2.0 if ok else 0.6)
            ax.set_title(f"{step / 60:.2f} s, {tag}", fontsize=7.2, color=INK, pad=2.5)
            ax.set_xlabel(f"xy {100 * math.hypot(dx, dy):.1f} cm, dz {100 * dz:.1f} cm", fontsize=7,
                          color=BLUE if ok else INK2, labelpad=2)
        axes[r, 0].text(0, 1.2, name, transform=axes[r, 0].transAxes, fontsize=8, color=INK, weight="bold")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.88, bottom=0.07, wspace=0.05, hspace=0.55)
    save(fig, "rollout_stable_vs_topple_front.png")


# ---------------------------------------------------------------- Fig. 12: instructed rollouts (seed 42)
def fig12():
    cap = Path("report/rollout_frames/instruct")
    rows = [("smol_s42", 10, "(a) SmolVLA baseline, Blue-to-Pink: correct", "pick up the blue cup and place it on the pink cup."),
            ("smol_s42", 1, "(b) SmolVLA baseline, Pink-to-Blue: correct", "pick up the pink cup and place it on the blue cup."),
            ("act_s42", 48, "(c) ACT, Pink-to-Blue: wrong direction", "pick up the pink object and place it on the blue object.")]
    steps = [(0, "start (0 s)"), (270, "grasp (4.5 s)"), (825, "end (13.75 s)")]
    crop = (185, 112, 445, 332)
    fig, axes = plt.subplots(3, 3, figsize=(5.6, 5.75))
    for r, (run, ep, title, instr) in enumerate(rows):
        for c, (st, lab) in enumerate(steps):
            ax = axes[r, c]
            ax.imshow(Image.open(cap / run / f"ep{ep:03d}" / f"front_{st:04d}.png").crop(crop))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#c8c8c8"); s.set_linewidth(0.6)
            if r == 0:
                ax.set_title(lab, fontsize=7.5, color=INK, pad=3)
        axes[r, 0].text(0, 1.06 if r else 1.2, f"{title}   “{instr}”", transform=axes[r, 0].transAxes,
                        fontsize=7, color=INK, va="bottom")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.005, wspace=0.04, hspace=0.2)
    for r in (1, 2):  # leave room for the row titles
        for ax in axes[r]:
            p = ax.get_position(); ax.set_position([p.x0, p.y0 - 0.025 * r, p.width, p.height])
    save(fig, "ch6_rollout.png")


# ---------------------------------------------------------------- Fig. 13: SmolVLA steps (seed 42)
def fig13():
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3), sharey=True, gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    for xs, ys, col, lab in [([1, 2, 3], [10, 30, 25], BLUE, "SmolVLA baseline (cup_instruct)"),
                             ([2, 3], [85, 84], ORANGE, "SmolVLA + recovery demos (cup_instruct_dart)")]:
        ax.plot(xs, ys, color=col, lw=1.6, marker="o", ms=5, mec="white", mew=1.0, label=lab)
        for x, v in zip(xs, ys):
            ax.annotate(f"{v}", (x, v), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7, color=INK)
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["10k", "20k", "30k"])
    ax.set_xlim(0.7, 3.3); ax.set_ylim(0, 100)
    ax.set_xlabel("training step", fontsize=7.5, color=INK2, labelpad=1)
    ax.set_ylabel("official-style success (%)", fontsize=7.5, color=INK2)
    ax.set_title("(a) Training steps", fontsize=8, color=INK, loc="left")
    style(ax)
    ax = axes[1]
    for i, v in enumerate([25, 22, 13]):
        ax.bar(i, v, 0.55, color=BLUE, zorder=2)
        ax.annotate(f"{v}", (i, v), textcoords="offset points", xytext=(0, 2.5), ha="center", fontsize=7, color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels(["50 (default)", "25", "10"])
    ax.set_xlabel("action steps executed per prediction", fontsize=7.5, color=INK2, labelpad=1)
    ax.set_title("(b) Baseline at 30k, action execution", fontsize=8, color=INK, loc="left")
    style(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7.2, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(w_pad=0.8)
    save(fig, "ch6_steps.png")


# ---------------------------------------------------------------- Fig. 14: 14-s outcome per direction (seed 42)
def fig14():
    modes = [("correct", "Still stacked at 14 s", AQUA), ("stacked_then_lost", "Stacked, then lost", YELLOW),
             ("lifted_near_miss(<4cm)", "Lifted, came within 4 cm", BLUE), ("lifted_far", "Lifted, never within 4 cm", ORANGE),
             ("never_lifted", "Never lifted", c6.GRAY), ("wrong_dir", "Wrong direction", c6.DARK)]
    res = {k: c6.watch_modes(c6.CAP / cap, c6.jsonl_of(f"logs/{log}.log")) for k, (cap, log) in c6.WATCH.items()}
    labels = [("act", "ACT"), ("smol", "SmolVLA baseline"), ("S4", "SmolVLA + recovery"), ("S5", "SmolVLA + long-distance")]
    dirs = [("blue_on_pink", "Blue-to-Pink"), ("pink_on_blue", "Pink-to-Blue")]
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    y, ticks = 0, []
    for key, name in labels:
        for d, dl in dirs:
            left, n = 0, sum(res[key][d].values())
            for m, _, col in modes:
                v = res[key][d][m]
                if v:
                    ax.barh(y, 100 * v / n, left=left, color=col, height=0.78, edgecolor="white", lw=0.8)
                    if 100 * v / n >= 6:
                        ax.text(left + 50 * v / n, y, str(v), ha="center", va="center", fontsize=6.8,
                                color="white" if col in (c6.DARK, BLUE, ORANGE) else INK)
                    left += 100 * v / n
            ticks.append((y, f"{name}: {dl} ({n})"))
            y += 1
        y += 0.35
    ax.set_yticks([t[0] for t in ticks]); ax.set_yticklabels([t[1] for t in ticks], fontsize=7.2)
    ax.invert_yaxis(); ax.set_xlim(0, 100); ax.margins(y=0.01)
    ax.set_xlabel("share of episodes (%); numbers are episode counts", fontsize=7.2, color=INK2, labelpad=1)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in modes], [l for _, l, _ in modes], frameon=False,
              fontsize=6.8, ncol=3, loc="lower center", bbox_to_anchor=(0.42, 1.0), handlelength=1.0,
              columnspacing=1.0, borderaxespad=0.2)
    style(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    save(fig, "ch6_modes.png")


# ---------------------------------------------------------------- Fig. 2: state machine (one row)
def fig2():
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    stages = [("Approach", "hover above\nthe cup"), ("Grasp", "align ≤ 8 mm,\nlower, close"), ("Lift", "record cup\noffset Δp"),
              ("Transfer", "move over\nbase cup"), ("Align, lower", "cups ≤ 4 mm\napart, lower"),
              ("Release", "open in place"), ("Retract", "lift away")]
    w, gap = 1.12, 0.2
    fig, ax = plt.subplots(figsize=(7.0, 0.9))
    ax.set_xlim(-0.02, len(stages) * (w + gap) - gap + 0.02); ax.set_ylim(0, 1); ax.axis("off")
    for i, (name, note) in enumerate(stages):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0.08), w, 0.84, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc="#e8f0fb", ec=BLUE, lw=0.9))
        ax.text(x + w / 2, 0.68, name, ha="center", va="center", fontsize=7.2, color=INK, weight="bold")
        ax.text(x + w / 2, 0.33, note, ha="center", va="center", fontsize=6.0, color=INK2, linespacing=1.15)
        if i:
            ax.add_patch(FancyArrowPatch((x - gap + 0.02, 0.5), (x - 0.02, 0.5), arrowstyle="-|>", mutation_scale=8,
                                         color=INK2, lw=0.9))
    save(fig, "state_machine_flow.png")


FIGS = {"2": fig2, "6": fig6, "7": fig7, "8": fig8, "9": fig9, "10": fig10, "11": fig11, "12": fig12, "13": fig13, "14": fig14}
if __name__ == "__main__":
    for k in ARGS or FIGS:
        FIGS[k]()
