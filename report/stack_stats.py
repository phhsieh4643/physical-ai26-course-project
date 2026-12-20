"""Stable-stack rate from watch captures: final blue-pink offset after release (xy <= 2 cm, z 8-10 cm)."""
import sys
from pathlib import Path

for root in sys.argv[1:]:
    eps = sorted(Path(root).glob("ep*/rel.txt"))
    ok = official = 0
    for f in eps:
        rows = [list(map(float, l.split())) for l in f.read_text().split("\n") if l.strip()]
        good = lambda r: (r[1] ** 2 + r[2] ** 2) ** 0.5 <= 0.02 and 0.08 <= r[3] <= 0.10
        official += any(good(r) for r in rows)
        ok += good(rows[-1])
    print(f"{root}: stable {ok}/{len(eps)}, official-condition reached {official}/{len(eps)}")
