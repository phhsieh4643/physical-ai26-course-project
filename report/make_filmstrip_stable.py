"""Filmstrip from a stable-stack run: one episode that stays stacked, one that topples after release.

Usage: .venv/bin/python report/make_filmstrip_stable.py [zh|en] [run_dir] [cam]
Default run: report/rollout_frames/stable_rel2_80k_s42 (submitted model, 14 s, success termination off).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

lang = sys.argv[1] if len(sys.argv) > 1 else "zh"
root = Path(sys.argv[2] if len(sys.argv) > 2 else "report/rollout_frames/stable_rel2_80k_s42")
cam = sys.argv[3] if len(sys.argv) > 3 else "front"
if lang == "zh":
    for fam in ("Noto Sans CJK TC", "Noto Sans Mono CJK TC"):
        if any(f.name == fam for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = fam
            break


def rows_of(ep):
    return [list(map(float, l.split())) for l in (ep / "rel.txt").read_text().splitlines() if l.strip()]


def good(r):
    return (r[1] ** 2 + r[2] ** 2) ** 0.5 <= 0.02 and 0.08 <= r[3] <= 0.10


eps = sorted(root.glob("ep*"))
stable = next(e for e in eps if good(rows_of(e)[-1]))
topple = next(e for e in eps if any(good(r) for r in rows_of(e)) and not good(rows_of(e)[-1]))
steps = [0, 180, 360, 480, 600, 825]
labels = {"zh": [f"第 14 秒仍維持堆疊（{stable.name}）", f"釋放後倒下（{topple.name}）"],
          "en": [f"stays stacked ({stable.name})", f"topples after release ({topple.name})"]}[lang]

fig, axes = plt.subplots(2, len(steps), figsize=(2.4 * len(steps), 2.1 * 2))
for r, ep in enumerate((stable, topple)):
    rel = {int(x[0]): x for x in rows_of(ep)}
    for c, s in enumerate(steps):
        ax = axes[r, c]
        ax.imshow(Image.open(ep / f"{cam}_{s:04d}.png"))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if s in rel:
            x = rel[s]
            xy, dz = 100 * (x[1] ** 2 + x[2] ** 2) ** 0.5, 100 * x[3]
            ax.set_xlabel(f"xy {xy:.1f} cm, dz {dz:.1f} cm", fontsize=7, color="#666666")
        if r == 0:
            ax.set_title(f"t = {s / 60:.3g} s", fontsize=9)
        if c == 0:
            ax.set_ylabel(labels[r], fontsize=9)
fig.tight_layout(pad=0.3)
out = Path("report/figures/zh" if lang == "zh" else "report/figures") / f"rollout_stable_vs_topple_{cam}.png"
fig.savefig(out, dpi=130)
print(out, stable.name, topple.name)
