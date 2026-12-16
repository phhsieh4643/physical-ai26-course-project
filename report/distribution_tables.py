"""Markdown tables of the dataset and evaluation distributions, on the grids of my_specs/.

Usage: python report/distribution_tables.py > report/distribution_tables.md
Cells use the same bins as store.py verify (object_pose 4x4 / >=3, image_augmentation 3x3 / >=5).
"""
import glob
import json

import numpy as np
import pandas as pd

from fixed_split import LIGHT, LIGHT_MIN, LIGHT_N, POSE, POSE_MIN, POSE_N, light_cell, pose_cell

NAME = {"blue_cup": "藍杯", "pink_cup": "粉杯"}
DATASETS = ["cup_v1", "cup_v2", "cup_v3", "cup_final"]
ROLLOUTS = {"E1 v1": "20261215-155055", "E2 v2": "20261215-172021", "E3 v3": "20261215-191619",
            "E4 v2+aug": "20261216-003608"}


def first_frames(root):
    df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/data/*/*.parquet")))
    return df.groupby("episode_index").first()


def edges(lo, hi, n):
    return np.linspace(lo, hi, n + 1)


def grid_table(counts, xr, yr, n, fmt, xlab, ylab, xfmt="{:.2f}", yfmt="{:.2f}", mark=None):
    xe, ye = edges(*xr, n), edges(*yr, n)
    head = f"| {ylab} ＼ {xlab} | " + " | ".join(f"{xfmt.format(xe[i])}–{xfmt.format(xe[i+1])}" for i in range(n)) + " |"
    lines = [head, "|" + "---|" * (n + 1)]
    for j in reversed(range(n)):
        row = []
        for i in range(n):
            v = counts.get((i, j))
            cell = fmt(v)
            if mark and mark(v):
                cell = f"**{cell}**"
            row.append(cell)
        lines.append(f"| {yfmt.format(ye[j])}–{yfmt.format(ye[j+1])} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def dataset_section(name):
    ff = first_frames(f"datasets/tung/{name}")
    out = [f"### {name}（{len(ff)} 筆）\n"]
    for obj in POSE:
        xy = np.stack(ff[f"object_position.{obj}"].to_numpy())[:, :2]
        cnt, outside = {}, 0
        for p in xy:
            c = pose_cell(obj, p)
            if c is None:
                outside += 1
            else:
                cnt[c] = cnt.get(c, 0) + 1
        ok = sum(1 for v in cnt.values() if v >= POSE_MIN)
        out.append(f"**{NAME[obj]}位置**：x {xy[:,0].min():.3f}–{xy[:,0].max():.3f}，y {xy[:,1].min():.3f}–{xy[:,1].max():.3f}；"
                   f"涵蓋格 {ok}/16（每格 ≥ {POSE_MIN} 筆，粗體 = 未涵蓋）；超出評估範圍 {outside} 筆\n")
        out.append(grid_table(cnt, *POSE[obj], POSE_N, lambda v: str(v or 0), "x", "y",
                              mark=lambda v: (v or 0) < POSE_MIN) + "\n")
    il = np.stack(ff["lighting.rect_light"].to_numpy())
    cnt = {}
    for p in il:
        c = light_cell(p)
        if c is not None:
            cnt[c] = cnt.get(c, 0) + 1
    ok = sum(1 for v in cnt.values() if v >= LIGHT_MIN)
    out.append(f"**燈光**：強度 {il[:,0].min():.0f}–{il[:,0].max():.0f}，色溫 {il[:,1].min():.0f}–{il[:,1].max():.0f} K；"
               f"涵蓋格 {ok}/9（每格 ≥ {LIGHT_MIN} 筆）\n")
    out.append(grid_table(cnt, *LIGHT, LIGHT_N, lambda v: str(v or 0), "強度", "色溫 K", "{:.0f}", "{:.0f}",
                          mark=lambda v: (v or 0) < LIGHT_MIN) + "\n")
    bl = np.stack(ff["object_position.blue_cup"].to_numpy())[:, :2]
    pk = np.stack(ff["object_position.pink_cup"].to_numpy())[:, :2]
    d = np.linalg.norm(bl - pk, axis=1)
    out.append(f"**兩杯距離**：平均 {d.mean():.3f} m，最小 {d.min():.3f}，最大 {d.max():.3f}\n")
    return "\n".join(out)


def rollout_section():
    out = ["## eval 的分布與各格成功率\n",
           "100 次評估的初始條件（seed 42，各模型相同）落在各格的次數，以及各模型在該格的成功次數。\n"]
    runs = {}
    for k, ts in ROLLOUTS.items():
        lines = [json.loads(l) for l in open(f"outputs/rollout/{ts}.jsonl")]
        runs[k] = [e for e in lines if e.get("type") == "episode"]
    base = next(iter(runs.values()))
    for obj in POSE:
        n = {}
        for e in base:
            c = pose_cell(obj, e["factors"]["object_position"][obj])
            n[c] = n.get(c, 0) + 1
        out.append(f"**{NAME[obj]}：評估次數**\n")
        out.append(grid_table(n, *POSE[obj], POSE_N, lambda v: str(v or 0), "x", "y") + "\n")
        out.append(f"**{NAME[obj]}：各模型成功次數（順序 E1 · E2 · E3 · E4）/ 該格評估次數**\n")
        succ = {}
        for k, eps in runs.items():
            for e in eps:
                c = pose_cell(obj, e["factors"]["object_position"][obj])
                succ.setdefault(c, {}).setdefault(k, 0)
                succ[c][k] += e["status"] == "succeeded"
        for c in succ:
            succ[c]["_n"] = n.get(c, 0)
        out.append(grid_table(succ, *POSE[obj], POSE_N,
                              lambda v: "–" if not v else " · ".join(str(v.get(k, 0)) for k in ROLLOUTS) + f" / {v['_n']}",
                              "x", "y") + "\n")
    n = {}
    for e in base:
        c = light_cell(e["factors"]["lighting"]["rect_light"])
        n[c] = n.get(c, 0) + 1
    out.append("**燈光：評估次數**\n")
    out.append(grid_table(n, *LIGHT, LIGHT_N, lambda v: str(v or 0), "強度", "色溫 K", "{:.0f}", "{:.0f}") + "\n")
    return "\n".join(out)


if __name__ == "__main__":
    print("## 資料集分布（依驗證規格的網格）\n")
    for d in DATASETS:
        print(dataset_section(d))
    print(rollout_section())
