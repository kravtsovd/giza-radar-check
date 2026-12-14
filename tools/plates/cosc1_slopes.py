"""Final receiver interval. Use the same two command arguments as cosc1.py.
https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7702557722
"""
import argparse,json
from pathlib import Path
import numpy as np
import cosc1 as c

PLAN="https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7702557722"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path)
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    z,x,v,_=c.read(a.file)
    y,p,_=c.first(z,x)
    use=(z>=1802)&(z<=2050)
    q=p[use]
    mu=float(q.mean())
    # steer all trials through the same center. Positive s indexes decreasing arrival times.
    s=np.arange(-30,31)/20
    values=[]
    for slope in s:
        res=c.scan(y[use],mu+slope*(q-mu),720)
        assert res["n"]==len(q)
        values.append(res["scores"])
    values=np.array(values)
    hi,ti=np.unravel_index(np.argmax(values),values.shape)
    ix=int(np.where(s==1)[0][0])
    best=int(np.argmax(values[ix])+720)
    checks=[]
    for t in [748,798]:
        col=values[:,t-720]
        opt=float(s[col.argmax()])
        ok=bool(col[ix]>max(col[-1-ix],col[30]))
        checks.append(dict(t=t,best_slope=opt,up=float(col[ix]),down=float(col[-1-ix]),
                     flat=float(col[30]),beats=ok,angle=.75<=opt<=1.25))
    processed=c.scan(v[use],q*0,720)
    passed=abs(best-748)<=10 and checks[0]["angle"] and checks[0]["beats"]
    answer=dict(plan=PLAN,n=len(q),depth_m=z[use].tolist(),mean_ms=mu,checks=checks,at_one_ms=best,
             global_t_ms=int(720+ti),global_slope=float(s[hi]),processed=processed,passed=passed,
             grid=dict(first_ms=720,step_ms=1,slopes=s.tolist(),score=values.tolist()))
    print(len(q),checks,best,720+ti,s[hi],processed["top_ms"],passed)
    (a.dest/"cosc1_slopes.json").write_text(json.dumps(answer,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    main()

