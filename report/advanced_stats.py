"""Statistics of the advanced-task (instructed stacking) datasets for README_zh.md chapter 6.

Usage (from the repo root): .venv/bin/python report/advanced_stats.py
Per dataset and instruction direction: episodes, frames, mean episode length, start distance between the cups
(first frame), share of episodes with the cups > 25 cm apart; per dataset: episode length mean ± sd; and the count of each instruction text.
Writes report/advanced_stats.json (read by report/make_readme_ch6_figs.py) and prints markdown tables.
"""
import glob
import json

import numpy as np
import pandas as pd

from distribution_tables import first_frames

DATASETS = [("指令資料集", "cup_instruct"), ("指令修正資料集", "cup_instruct_dart"),
            ("長距離粉疊藍修正示範", "cup_dart_farpink"), ("S5 資料集", "cup_instruct_s5"),
            ("搬運修正示範", "cup_dart_farpink2"), ("搬運修正資料集", "cup_instruct_s6")]


def direction(task):
    t = task.lower()
    return "blue_on_pink" if t.index("blue") < t.index("pink") else "pink_on_blue"


def load(name):
    root = f"datasets/OAO4643/{name}"
    eps = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/meta/episodes/*/*.parquet")))
    fps = json.load(open(f"{root}/meta/info.json"))["fps"]
    ff = first_frames(root)
    blue = np.stack(ff["object_position.blue_cup"].to_numpy())[:, :2]
    pink = np.stack(ff["object_position.pink_cup"].to_numpy())[:, :2]
    eps = eps.set_index("episode_index").loc[ff.index]
    eps["task"] = [t[0] for t in eps["tasks"]]
    eps["direction"] = [direction(t) for t in eps["task"]]
    eps["distance"] = np.linalg.norm(blue - pink, axis=1)
    eps["seconds"] = eps["length"] / fps
    return eps


def main():
    out = {}
    print("| 資料集 | 方向 | 筆數 | 幀數 | 平均長度（秒） | 兩杯起始距離（cm，平均 ± 標準差） | 距離 > 25 cm |")
    print("|---|---|---|---|---|---|---|")
    for label, name in DATASETS:
        e = load(name)
        out[name] = {"distance": {}, "tasks": e["task"].value_counts().to_dict()}
        for d, dl in (("blue_on_pink", "藍疊粉"), ("pink_on_blue", "粉疊藍")):
            s = e[e["direction"] == d]
            out[name]["distance"][d] = (100 * s["distance"]).round(2).tolist()
            if len(s) == 0:
                continue
            far = int((s["distance"] > 0.25).sum())
            print(f"| {label} | {dl} | {len(s):,} | {int(s['length'].sum()):,} | {s['seconds'].mean():.1f} | "
                  f"{100 * s['distance'].mean():.1f} ± {100 * s['distance'].std():.1f} | {far}（{100 * far / len(s):.0f}%） |")
    print()
    print("| 資料集 | 筆數 | 總幀數 | 每筆長度（秒，平均 ± 標準差） | 兩杯起始距離（cm） |")
    print("|---|---|---|---|---|")
    for label, name in DATASETS:
        e = load(name)
        print(f"| {label} | {len(e):,} | {int(e['length'].sum()):,} | {e['seconds'].mean():.2f} ± {e['seconds'].std():.2f} | "
              f"{100 * e['distance'].mean():.1f} |")
    print()
    print("| 資料集 | " + " | ".join(sorted(out["cup_instruct"]["tasks"])) + " |")
    print("|---|" + "---|" * len(out["cup_instruct"]["tasks"]))
    for label, name in DATASETS:
        print(f"| {label} | " + " | ".join(str(out[name]["tasks"].get(t, 0)) for t in sorted(out["cup_instruct"]["tasks"])) + " |")
    json.dump(out, open("report/advanced_stats.json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
