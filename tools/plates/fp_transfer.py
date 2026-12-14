"""A selected 4-8 Hz band on new dates. See fp01.py for the first 60 days.
https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7701082779
https://doi.org/10.15778/RESIF.ZU2015
"""
import argparse, json
from pathlib import Path
from datetime import timedelta
import numpy as np
import fp01 as base

PLAN="https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7701082779"
STATIONS=["FP01","FP02","FP03"]


def read(root,store,station):
    folder=root/station
    cache=store/station
    cache.mkdir(parents=True,exist_ok=True)
    entries=[]
    by_date={}
    for k in range(60,90):
        dt=base.START+timedelta(days=k)
        rec,y=base.day_score(dt,folder,cache,station)
        entries.append(rec)
        if y is not None:
            for h,x in zip(rec['utc_hours'],y,strict=True):
                by_date[(k,h)]=x
            rec["selected"]=base.describe(y[:,:,1])
        print(station,dt,len(rec["utc_hours"]),flush=True)
    return entries,by_date


def measure(t,keys):
    assert base.FILTERS[1]==(4,8)
    selected=[];original=[];wide=[]
    for dates in [sorted(u for u in keys if u[0]<75),sorted(u for u in keys if u[0]>=75)]:
        if not dates:
            return dict(adequate=False,positive_control=False,reliable_short=False,reason="empty half")
        x=np.stack([t[k]for k in dates])
        selected.append(base.describe(x[:,:,1],True))
        original.append(base.describe(x[:,:,:7].mean(axis=2),True))
        wide.append(base.describe(x[:,:,7],True))
    adequate=all(v["hour"]["picks"]["n"]>=48 for v in selected)
    check=adequate and all(v["hour"]["stack"]["hit"]for v in selected)
    snippet=[a["short"]["picks"] for a in selected]
    passes=check and all(a["hit"]*2>=a["n"] and a["closer_than_each"] for a in snippet)
    return dict(adequate=adequate,positive_control=check,reliable_short=passes,
                selected=selected,seven=original,wide=wide)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("data","out","cache"):
        parser.add_argument("--"+field,required=True,type=Path)
    parser.add_argument("--prepare",choices=STATIONS)
    a=parser.parse_args()
    if a.prepare:
        read(a.data,a.cache,a.prepare)
        return
    daily={};traces={}
    for s in STATIONS:
        daily[s],traces[s]=read(a.data,a.cache,s)
    same=set.intersection(*(set(t) for t in traces.values()))
    stats={};common={}
    for s,t in traces.items():
        stats[s]=measure(t,set(t))
        common[s]=measure(t,same)
        for tag,record in [("all",stats[s]),("same",common[s])]:
            for method in ("selected","seven","wide"):
                if method not in record:
                    continue
                print(tag,s,method,[(v["hour"]["stack"]["lag_s"],v["hour"]["picks"]["n"],v["short"]["picks"]["hit"],v["short"]["picks"]["n"])for v in record[method]])
    # select on old dates only. Do not replace a failed band or drop a neighboring station after a read.
    unresolved=(not all(x["adequate"] for x in common.values()) or not common["FP01"]["positive_control"]
                or any(t[k]["positive_control"] for t in (stats,common) for k in STATIONS[1:]))
    answer=dict(plan=PLAN,source=base.PLAN,archive="https://doi.org/10.15778/RESIF.ZU2015",
        script_sha256=base.digest(Path(__file__)),analysis_sha256=base.digest(Path(base.__file__)),
        station_metadata="https://ws.resif.fr/fdsnws/station/1/query?network=ZU&starttime=2016-03-15&endtime=2016-05-13&channel=HHZ&level=channel&format=text",
        procedure="4 to 8 Hz fixed after looking at the earlier dates. Same UTC hours also evaluated on two nearby stations. Wells do not provide a new independent depth for this test.",
        dates=["2016-03-15/2016-03-29","2016-03-30/2016-04-13"],
        all_hours=stats,common_hours=common,unresolved_specificity=unresolved,
        daily=daily,common_day_indices_and_utc_hours=sorted(same))
    a.out.write_text(json.dumps(answer,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    main()

