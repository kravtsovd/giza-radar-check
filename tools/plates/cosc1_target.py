"""Targeted check from the first interval on deeper receivers. Run after cosc1.py and cosc1.py --check.
https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7702471625
"""
import argparse,json
from pathlib import Path
import numpy as np
import cosc1 as c

PLAN="https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7702471625"
FIRST="2c89e45a0830458ed2129b8cb5f622190702adc696dccb395830ad862b1decd1"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("folder",type=Path)
    a=p.parse_args()
    buf=(a.folder/"cosc1_first.json").read_bytes()
    assert c.sha(buf)==FIRST
    training=json.loads(buf)
    tau=training["upper"]["up"]["ref_max_time_ms"]
    assert tau==training["upper"]["processed"]["ref_max_time_ms"]==798
    z,x,v,_=c.read(a.archive)
    y,t,_=c.first(z,x)
    check=c.stage(z,y,v,t,950,1800,700,tau)
    which=(z>=950)&(z<=1800)
    mu=t[which].mean()
    # fix the depth-averaged recording time for each putative two-way time.
    check["centered_wrong"]=c.scan(y[which],2*mu-t[which],700,tau)
    check["centered_flat"]=c.scan(y[which],np.full(which.sum(),mu),700,tau)
    for key,r in check.items():
        if not isinstance(r,dict):
            continue
        a0=np.asarray(r["scores"])
        valid=np.arange(tau-15,tau+16)-700
        peak=int(valid[np.argmax(a0[valid])]+700)
        r.update(nearby_ms=peak,held_relative=r["at_held_score"]/r["top_score"],
                 in_tolerance=abs(r["top_ms"]-tau)<=15,nearby_relative=float(np.max(a0[valid])/r["top_score"]))
        print(key,r["n"],r["top_ms"],peak,round(r["at_held_score"],6),round(r["held_relative"],4))
    global_ok=all(check[k]["in_tolerance"]for k in ("up","processed"))
    centered=check["up"]["at_held_score"]>max(check[k]["at_held_score"]for k in ("centered_flat","centered_wrong"))
    later=check["up"]["at_held_score"]>max(check[k]["at_held_score"]for k in ("flat","wrong"))
    out=dict(plan=PLAN,early_digest=FIRST,mean_p_ms=float(mu),target=c.distance(z,t,tau),
      peaks={k:c.distance(z,t,check[k]["top_ms"])for k in ("up","processed")},
      beats_centered=centered,beats_uncentered=later,both_within_15ms=global_ok,
      targeted_pass=centered and global_ok,profiles=check)
    print(out["target"],out["peaks"],centered,later,global_ok)
    (a.folder/"cosc1_target.json").write_text(json.dumps(out,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    main()

