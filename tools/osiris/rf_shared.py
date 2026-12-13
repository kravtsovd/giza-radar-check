"""Do the jointly selected narrow windows include the best range-frequency point?
Exploratory reconstruction after the location was found.
Original window test and replica: tools/osiris/paired_windows.py and https://www.accadradinuovo.com/Lab/giza_sar_verifica_en.html
Range comparison: https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7665400908
"""
from paired_windows import endpoints,geometry,record,DEPTH,support
import argparse,json
from pathlib import Path
import numpy as np

def main(a):
    src=a.fine/'common_real.json'
    logged=a.fine/'paired_real.json'
    ref=json.loads(src.read_bytes())['cases']['raw']
    prior=json.loads(logged.read_bytes())['cases']['raw']
    scale=geometry(a)
    tests=[endpoints(a,'raw',k,scale,ref[k]) for k in ('G','F')]
    pairs=[u+v for u,v in zip(tests[0][0],tests[1][0])]
    assert pairs==prior['rows']
    joint=np.array([bool(q[0] and q[4]) for q in pairs])
    left,right=(results[1][128:]>0 for results in tests)
    both=left&right
    # intersect before requiring ten adjacent sites so a point in a separate run does not count.
    eligible=np.stack([support(both[:,i],10)>0 for i in range(len(DEPTH))],axis=1)
    assert int(eligible[:,24,joint].any(0).sum())==prior['ten_shared_points_13d25_both_pass']
    assert DEPTH[24]==13.25
    table={}
    for label,q in [('G',left),('F',right),('both',both),('ten',eligible),('valid',eligible&joint[None,None,:])]:
        table[label]=q.sum(axis=2).astype(int).tolist()
    return dict(code=record(Path(__file__)),common=record(src),pairs=record(logged),positions=list(range(128,149)),
          labels=DEPTH.tolist(),counts=table,windows=int(joint.sum()),shared=int(eligible[:,24,joint].any(0).sum()),
          valid_starts_13d25=[np.flatnonzero(row&joint).tolist() for row in eligible[:,24]])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for part in ('iceye','fine','coarse','out'):p.add_argument('--'+part,type=Path,required=True)
    a=p.parse_args()
    v=main(a)
    with a.out.open('x') as f:json.dump(v,f,separators=(',',':'),allow_nan=False);f.write('\n')
    print(record(a.out))
    for k,t in v['counts'].items():print(k,[q[24] for q in t])
