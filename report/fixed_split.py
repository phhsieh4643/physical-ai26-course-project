"""Success rate of each policy on a FIXED split: the runs that dataset v1 covers vs. the runs it does not.

store.py compare uses the coverage of each policy's own training set, so the in/out groups change
between rounds. Here every policy is scored on the same split, defined by v1's coverage with the
grids and minimums of my_specs/ (object_pose: 4x4 cells, >= 3 episodes; image_augmentation: 3x3, >= 5).

Usage: python report/fixed_split.py datasets/tung/cup_v1 <rollout.jsonl> [...]
"""
import glob
import json
import sys

import numpy as np
import pandas as pd

POSE = {"blue_cup": ((8.80, 9.00), (6.38, 6.58)), "pink_cup": ((9.00, 9.20), (6.38, 6.58))}
POSE_N, POSE_MIN = 4, 3
LIGHT = ((2500.0, 8000.0), (3000.0, 6500.0))
LIGHT_N, LIGHT_MIN = 3, 5


def cell(v, lo, hi, n):
    if not (lo <= v <= hi):
        return None
    return min(int((v - lo) / (hi - lo) * n), n - 1)


def pose_cell(name, xy):
    (x0, x1), (y0, y1) = POSE[name]
    i, j = cell(xy[0], x0, x1, POSE_N), cell(xy[1], y0, y1, POSE_N)
    return None if i is None or j is None else (i, j)


def light_cell(il):
    (a0, a1), (b0, b1) = LIGHT
    i, j = cell(il[0], a0, a1, LIGHT_N), cell(il[1], b0, b1, LIGHT_N)
    return None if i is None or j is None else (i, j)


def covered_cells(root):
    df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/data/*/*.parquet")))
    first = df.groupby("episode_index").first()
    counts = {k: {} for k in ("blue_cup", "pink_cup", "light")}
    for _, r in first.iterrows():
        for name in POSE:
            c = pose_cell(name, np.asarray(r[f"object_position.{name}"]))
            if c is not None:
                counts[name][c] = counts[name].get(c, 0) + 1
        c = light_cell(np.asarray(r["lighting.rect_light"]))
        if c is not None:
            counts["light"][c] = counts["light"].get(c, 0) + 1
    return {k: {c for c, n in v.items() if n >= (LIGHT_MIN if k == "light" else POSE_MIN)}
            for k, v in counts.items()}


def main(root, logs):
    cov = covered_cells(root)
    print(f"v1 covered cells: blue {len(cov['blue_cup'])}/16, pink {len(cov['pink_cup'])}/16, "
          f"light {len(cov['light'])}/9")
    for path in logs:
        lines = [json.loads(l) for l in open(path)]
        ckpt = lines[0]["checkpoint"].split("/")[2]
        res = {"in": [0, 0], "out": [0, 0], "pose_in": [0, 0], "pose_out": [0, 0]}
        for e in lines[1:]:
            if e.get("type") != "episode":
                continue
            f = e["factors"]
            pose_ok = all(pose_cell(n, f["object_position"][n]) in cov[n] for n in POSE)
            ok = pose_ok and light_cell(f["lighting"]["rect_light"]) in cov["light"]
            s = e["status"] == "succeeded"
            for key, flag in (("in" if ok else "out", 1), ("pose_in" if pose_ok else "pose_out", 1)):
                res[key][0] += s
                res[key][1] += 1
        fmt = lambda k: f"{res[k][0]}/{res[k][1]}"
        print(f"{ckpt:16s} all-axes  in v1 coverage {fmt('in'):>7s}   outside {fmt('out'):>7s}   |"
              f"  pose only  in {fmt('pose_in'):>7s}   outside {fmt('pose_out'):>7s}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
