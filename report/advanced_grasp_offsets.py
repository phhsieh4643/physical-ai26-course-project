"""S0 grasp offset at the first gripper close (README 6.5.2), from a rollout_trace.py capture (trace.txt per episode).

Usage: python3 report/advanced_grasp_offsets.py <trace capture dir> <rollout .jsonl>; output saved in report/data/s0_grasp_offsets.tsv
"""
import json,sys,glob,os
cap,log=sys.argv[1],sys.argv[2]
eps={e['episode']:e for e in (json.loads(l) for l in open(log)) if e.get('type')=='episode'}
print("ep  方向  關閉步  手-目標 dx dy dz(mm)  |xy|  結果")
for d in sorted(glob.glob(cap+"/ep*")):
    k=int(d[-3:]); f=d+"/trace.txt"
    if k not in eps or not os.path.exists(f): continue
    R=[list(map(float,l.split())) for l in open(f)]
    ins=eps[k]['instruction'].lower(); blue_top=ins.index('blue')<ins.index('pink')
    c=next((r for r in R if r[8]<0),None)
    if c is None: print(k,"never closed"); continue
    s,dx,dy,dz,t,hx,hy,hz,g=c
    # hand relative to target cup
    tx,ty,tz=(hx-dx,hy-dy,hz-dz) if blue_top else (hx,hy,hz)
    last=R[-1]; zz=last[3]*(1 if blue_top else -1)
    ok=(last[1]**2+last[2]**2)**.5<=0.02 and 0.08<=zz<=0.10
    lifted=max(r[3]*(1 if blue_top else -1) for r in R)>0.03
    print(k,"藍→粉" if blue_top else "粉→藍",int(s),"%5.0f %5.0f %5.0f"%(tx*1000,ty*1000,tz*1000),"%4.0f"%((tx*tx+ty*ty)**.5*1000),"成功" if ok else "拿起" if lifted else "沒拿起")
