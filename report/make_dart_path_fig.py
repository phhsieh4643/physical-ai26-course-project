"""Hand path of normal vs correction (DART-inspired) demonstrations, seen from above (presentation figure).

The hand position comes from Franka Panda forward kinematics on observation.state. Each approach (start -> grasp point,
until the gripper command turns negative) is rotated so that it runs along +x; y is the sideways distance from the
straight line. Demonstrations whose path leaves the line by more than 1.2 cm are counted as correction demonstrations
(SM_DART_PROB=0.5 shifts the hand 1.5-4 cm off the cup during the hover; the deviation of the normal ones stays below 1 cm).
In cup_instruct_dart the correction-strategy episodes start at index 672 (the first 672 come from cup_instruct).
usage: .venv/bin/python report/make_dart_path_fig.py <dataset dir> <first episode> <n episodes> <highlight normal> <highlight correction> <out.png>
"""
import glob
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 10})
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
A = [0, 0, 0, 0.0825, -0.0825, 0, 0.088]
D = [0.333, 0, 0.316, 0, 0.384, 0, 0]
AL = [0, -np.pi / 2, np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2, np.pi / 2]


def fk(q):
    """Hand (TCP) position of the Franka Panda in its base frame (modified DH)."""
    T = np.eye(4)
    for a, d, al, th in zip(A, D, AL, q):
        ca, sa, ct, st = np.cos(al), np.sin(al), np.cos(th), np.sin(th)
        T = T @ np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])
    return (T @ np.array([0, 0, 0.107 + 0.1034, 1]))[:3]


def approach(e):
    q = np.stack(e["observation.state"].to_numpy())[:, :7]
    act = np.stack(e["action"].to_numpy())
    tc = int(np.argmax(act[:, 7] < 0))
    p = np.array([fk(x) for x in q[10:tc + 1]])[:, :2]
    u = (p[-1] - p[0]) / np.linalg.norm(p[-1] - p[0])
    rel = p - p[-1]
    along = rel @ u                                  # negative: still before the grasp point
    side = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
    return along * 100, side * 100


def main(root, first, n, hi_norm, hi_rec, out):
    fs = sorted(glob.glob(f"{root}/data/chunk-*/*.parquet"))
    eps = range(first, first + n)
    df = pd.concat(pd.read_parquet(f, columns=["episode_index", "frame_index", "observation.state", "action"],
                                   filters=[("episode_index", ">=", first), ("episode_index", "<", first + n)]) for f in fs)
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=300)
    counts = {"normal": 0, "correction": 0}
    for ep in eps:
        x, y = approach(df[df.episode_index == ep].sort_values("frame_index"))
        kind = "correction" if y.max() > 1.2 else "normal"
        counts[kind] += 1
        c = ORANGE if kind == "correction" else BLUE
        hi = ep in (hi_norm, hi_rec)
        ax.plot(x, y, color=c, lw=2.0 if hi else 0.8, alpha=1 if hi else 0.35, zorder=3 if hi else 2,
                solid_capstyle="round")
    ax.set_xlim(right=1)
    ax.set_ylim(0, None)
    ax.set_xlabel("Distance to the grasp point along the approach (cm)", color=INK)
    ax.set_ylabel("Sideways offset (cm)", color=INK)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=BLUE, lw=2), Line2D([], [], color=ORANGE, lw=2)],
              [f"Normal demonstration ({counts['normal']})", f"Correction demonstration ({counts['correction']})"],
              frameon=False, loc="upper left", fontsize=9)
    name = root.rstrip('/').split('/')[-1]
    ax.set_title(f"Hand path during the approach, seen from above ({name}, episodes {first}-{first + n - 1})",
                 fontsize=10, color=INK, loc="left")
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("saved", out, counts)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
