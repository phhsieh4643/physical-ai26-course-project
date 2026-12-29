"""Failure modes of a watch-mode run of the instructed task (classification used in README 6.5).

Usage: python3 report/advanced_watch_modes.py <capture dir> <rollout .jsonl>
Priority: correct (final) > stacked_then_lost > wrong_dir (ever) > lifted_near_miss (<4 cm) / lifted_far > never_lifted.
"""
import json,sys
from pathlib import Path
cap,log=sys.argv[1],sys.argv[2]
eps=[json.loads(l) for l in open(log) if '"episode"' in l]
eps=[e for e in eps if e.get("type")=="episode"]
from collections import Counter,defaultdict
C=defaultdict(Counter); det=defaultdict(list)
for e in eps:
    t=e["instruction"].lower(); d="b>p" if t.index("blue")<t.index("pink") else "p>b"
    s=1 if d=="b>p" else -1
    rows=[list(map(float,l.split())) for l in (Path(cap)/f"ep{e['episode']:03d}"/"rel.txt").read_text().splitlines() if l.strip()]
    def st(r,tol=0.02): xy=(r[1]**2+r[2]**2)**.5; return xy<=tol and 0.08<=s*r[3]<=0.10
    last=rows[-1]
    if st(last): m="correct"
    elif any(st(r) for r in rows): m="stacked_then_lost"
    elif any(-s*r[3]>=0.08 and (r[1]**2+r[2]**2)**.5<=0.02 for r in rows): m="wrong_dir"
    elif any(s*r[3]>0.03 for r in rows):
        # lifted; how close it got
        mn=min((r[1]**2+r[2]**2)**.5 for r in rows if s*r[3]>0.06) if any(s*r[3]>0.06 for r in rows) else 9
        m="lifted_near_miss(<4cm)" if mn<0.04 else "lifted_far"
    else: m="never_lifted"
    C[d][m]+=1; det[(d,m)].append((e['episode'],round(last[1]*100,1),round(last[2]*100,1),round(last[3]*100,1)))
for d in C: print(d,dict(C[d]))
for k,v in det.items():
    if k[1]!="correct": print(k,v[:12])
