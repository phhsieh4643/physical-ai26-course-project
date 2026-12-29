"""Training-loss curves for the report, parsed from the lerobot-train logs.

Usage: python report/plot_loss.py logs/train_v1.log [logs/train_v2.log ...]
Series colors follow the dataset (v1 blue, v2 orange, v3 aqua), never the run order.
"""
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"v1": "#257de0", "v2": "#f47230", "v3": "#00b894", "final": "#f2a600"}
LABELS = {"v1": "v1 baseline", "v2": "v2 refined", "v3": "v3 random-add", "final": "final"}
LOG_FREQ = 200  # --log_freq used for every run
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def parse(path):
    steps, losses = [], []
    text = Path(path).read_text(errors="ignore").replace("\r", "\n")
    # The log rounds the step to "1K", "2K", ...; one line is written every LOG_FREQ steps,
    # so the exact step is (line index + 1) * LOG_FREQ.
    for i, m in enumerate(re.finditer(r"step:\S+.*?loss:([\d.]+)", text)):
        steps.append((i + 1) * LOG_FREQ)
        losses.append(float(m.group(1)))
    return steps, losses


def main(paths):
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    runs = []
    for p in paths:
        key = re.search(r"train_(\w+)\.log", p).group(1)
        steps, losses = parse(p)
        runs.append((key, steps, losses))
        # The curves end within 0.005 of each other, so end labels would collide: use a legend.
        ax.plot(steps, losses, color=COLORS[key], lw=1.6, solid_capstyle="round",
                label=f"{LABELS[key]} (final {losses[-1]:.3f})")
    ax.set_yscale("log")
    ax.set_xlabel("training step", color=INK2, fontsize=9)
    ax.set_ylabel("training loss (log scale)", color=INK2, fontsize=9)
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
    if len(paths) == 1:
        key, steps, losses = runs[0]
        ax.set_title(f"ACT training loss, {LABELS[key]} (final {losses[-1]:.3f})",
                     color=INK, fontsize=10, loc="left")
    else:
        ax.set_title("ACT training loss (identical hyperparameters)", color=INK, fontsize=10, loc="left")
        leg = ax.legend(frameon=False, fontsize=8, loc="upper right")
        for t in leg.get_texts():
            t.set_color(INK)
    fig.tight_layout()
    out = Path("report/figures/en") / ("loss_" + "_".join(r[0] for r in runs) + ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(out, [(r[0], len(r[2]), r[2][0], r[2][-1]) for r in runs])


if __name__ == "__main__":
    main(sys.argv[1:])
