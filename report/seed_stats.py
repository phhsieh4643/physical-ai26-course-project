"""Mean and sample standard deviation over evaluation seeds.

Usage: python3 report/seed_stats.py   (reads logs/seeds/known.tsv + logs/seeds/results.tsv)
Prints a markdown table and writes report/seed_stats.json.
"""
import json
import statistics as st
from collections import defaultdict

ORDER = ["final60k", "final60k_h50", "final80k", "final80k_h50", "rel80k", "rel80k_h50", "rel2_80k", "rel2_80k_h50", "slow80k",
         "abl_NN", "abl_NW", "abl_WN", "abl_WW", "abl_WN_aug", "abl_WW_aug"]
vals = defaultdict(dict)  # (test, name) -> {seed: value}
for f in ("logs/seeds/known.tsv", "logs/seeds/results.tsv"):
    for line in open(f):
        if line.strip():
            t, n, s, v = line.split()
            vals[(t, n)][s] = float(v)

out = {}
print("| model | official mean ± SD (n) | seeds | stable mean ± SD (n) | seeds |")
print("|---|---|---|---|---|")
for n in ORDER:
    row, cells = {}, []
    for t in ("official", "stable"):
        d = vals.get((t, n), {})
        xs = [d[s] for s in [x for x in ("42", "7", "1", "2", "3") if x in d]]
        m = st.mean(xs) if xs else float("nan")
        sd = st.stdev(xs) if len(xs) > 1 else 0.0
        row[t] = dict(mean=m, sd=sd, n=len(xs), per_seed={s: d[s] for s in [x for x in ("42", "7", "1", "2", "3") if x in d]})
        cells += [f"{m:.1f} ± {sd:.1f} ({len(xs)})", " ".join(f"{d[s]:.0f}" for s in [x for x in ("42", "7", "1", "2", "3") if x in d])]
    out[n] = row
    print(f"| {n} | " + " | ".join(cells) + " |")
json.dump(out, open("report/seed_stats.json", "w"), indent=1)
