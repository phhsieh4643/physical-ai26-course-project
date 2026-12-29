"""Filmstrip of captured policy rollouts: rows = episodes, columns = time."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

root = Path("report/rollout_frames")
rows = [("v2", "ep000", "v2 policy, success"), ("v2", "ep001", "v2 policy, failure"),
        ("v1", "ep000", "v1 policy, failure")]
steps = [0, 240, 480, 525, 720, 1185]
cam = sys.argv[1] if len(sys.argv) > 1 else "front"
out = Path(f"report/figures/rollout_filmstrip_{cam}.png")
fig, axes = plt.subplots(len(rows), len(steps), figsize=(2.4 * len(steps), 1.95 * len(rows)))
for r, (pol, ep, label) in enumerate(rows):
    for c, s in enumerate(steps):
        ax = axes[r, c]
        ax.imshow(Image.open(root / pol / ep / f"{cam}_{s:04d}.png"))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if r == 0:
            ax.set_title(f"t = {s / 60:.2g} s", fontsize=9)
        if c == 0:
            ax.set_ylabel(label, fontsize=9)
fig.tight_layout(pad=0.3)
fig.savefig(out, dpi=130)
print(out)
