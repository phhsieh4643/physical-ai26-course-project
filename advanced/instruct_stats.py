"""Per-direction results of the instruction-conditioned task.

Usage:
  python3 advanced/instruct_stats.py official <rollout log .jsonl>
      success rate per instruction direction, from the official-style run
      (advanced/eval/cup_stacking_instruct_eval.py through scripts/rollout.py)
  python3 advanced/instruct_stats.py watch <capture dir> <rollout log .jsonl>
      the same episodes run by report/stable_test/rollout_watch.py (success termination off, 14 s):
      final state of each episode classified as
        correct  - the instructed cup rests on the other one (|xy| <= 2 cm, dz 8-10 cm)
        wrong    - the other cup rests on the instructed one (stacked in the wrong direction)
        other    - not stacked at the end (dropped, toppled, never grasped, ...)
Prints a markdown table and one JSON line (for scripts).
"""
import json
import sys
from pathlib import Path

DIRS = {"blue_on_pink": "藍疊粉（blue on pink）", "pink_on_blue": "粉疊藍（pink on blue）"}


def direction(instruction: str) -> str:
    """'pick up the blue ... on the pink ...' -> blue_on_pink; the reverse -> pink_on_blue."""
    text = instruction.lower()
    return "blue_on_pink" if text.index("blue") < text.index("pink") else "pink_on_blue"


def episodes(log):
    rows = [json.loads(l) for l in open(log) if l.strip()]
    return [r for r in rows if r.get("type") == "episode"]


def stacked(dx, dy, dz):
    """+1: blue resting on pink, -1: pink resting on blue, 0: neither (offset = blue - pink)."""
    if (dx * dx + dy * dy) ** 0.5 > 0.02:
        return 0
    return 1 if 0.08 <= dz <= 0.10 else -1 if -0.10 <= dz <= -0.08 else 0


def official(log):
    res = {d: [0, 0] for d in DIRS}
    for e in episodes(log):
        d = direction(e["instruction"])
        res[d][1] += 1
        res[d][0] += e["status"] == "succeeded"
    tot = [sum(v[0] for v in res.values()), sum(v[1] for v in res.values())]
    print("| 方向 | 成功 | 成功率 |\n|---|---|---|")
    for d, (k, n) in res.items():
        print(f"| {DIRS[d]} | {k}/{n} | {100 * k / max(n, 1):.1f}% |")
    print(f"| 全部 | {tot[0]}/{tot[1]} | {100 * tot[0] / max(tot[1], 1):.1f}% |")
    print(json.dumps({"official": {d: v for d, v in res.items()}, "total": tot}))


def watch(cap_dir, log):
    eps = episodes(log)
    res = {d: {"correct": 0, "wrong": 0, "other": 0, "n": 0} for d in DIRS}
    for e in eps:
        f = Path(cap_dir) / f"ep{e['episode']:03d}" / "rel.txt"
        if not f.exists():
            continue
        rows = [list(map(float, l.split())) for l in f.read_text().splitlines() if l.strip()]
        d = direction(e["instruction"])
        want = 1 if d == "blue_on_pink" else -1
        got = stacked(*rows[-1][1:4])
        res[d]["n"] += 1
        res[d]["correct" if got == want else "wrong" if got == -want else "other"] += 1
    print("| 方向 | 回合 | 疊對且疊穩 | 疊錯方向 | 其他失敗 |\n|---|---|---|---|---|")
    for d, r in res.items():
        n = max(r["n"], 1)
        print(f"| {DIRS[d]} | {r['n']} | {r['correct']}（{100 * r['correct'] / n:.0f}%） | "
              f"{r['wrong']}（{100 * r['wrong'] / n:.0f}%） | {r['other']}（{100 * r['other'] / n:.0f}%） |")
    print(json.dumps({"watch": res}))


if __name__ == "__main__":
    mode = sys.argv[1]
    official(sys.argv[2]) if mode == "official" else watch(sys.argv[2], sys.argv[3])
