"""Read the marginal rulers in the Bologna slide. See bracket_plan.json."""
from pathlib import Path
import hashlib
import argparse
import json
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
PLAN=HERE/'bracket_plan.json'
RULES=json.loads(PLAN.read_text())

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def center(a,box,tip=False,threshold=None):
    l,r,y=box
    off=7 if tip else 4
    ys=np.arange(y-off,y+off+1)
    ink=a[ys,l:r]
    v=(ink.min(1) if tip else ink.mean(1))
    b=np.percentile(v,82.)
    w=np.maximum(b-v,0.)
    if w.max()<8:
        raise ValueError(f"missing ink at {box}")
    if tip:
        return float(ys[w>=(threshold or .35)*w.max()].max())
    w[w<(threshold or .15)*w.max()]=0.
    return float(ys@w/w.sum())

def read(f,inp):
    img=Image.open(f).convert('RGB')
    assert list(img.size)==inp["size"]
    a=np.asarray(img).astype(float)[:,:,:2].mean(2)
    points={k:[center(a.T if k=='width' else a,b,k=='depth' and i==1)
               for i,b in enumerate(inp[k])] for k in ['height','depth','total','width']}
    h,d,t=[y-x for x,y in [points[k] for k in ['height','depth','total']]]
    w,m,e=points["width"]
    H,D=RULES["labels_m"]['height'],RULES["labels_m"]['depth']
    delta=(H*d-D*h)/(2*(H+D))
    return dict(file=inp["file"],sha256=sha(f),points_px=points,
                lengths_px=dict(height=h,depth=d,total=t,width=e-w,right=e-m),
                tip_test_px=[center(a,inp['depth'][1],True,q) for q in [.15,.35,.55,.75]],
                implied_depth_from_segment_m=H*d/h,
                implied_depth_from_full_m=H*t/h-H,
                implied_depth_from_abs_difference_m=H*(t-h)/h,
                predicted_span_for_label_px=D*h/H,
                shift_per_endpoint_to_match_px=delta,
                depth_limits_m={str(i):[H*(d-2*i)/(h+2*i),H*(d+2*i)/(h-2*i)]
                               for i in range(1,6)},
                mismatch_depth_pct=100*(H*d/(h*D)-1.),
                pct_of_width_on_right=100*(e-m)/(e-w),
                width_if_equal_scales_m=H*(e-w)/h,
                shift_required_for_half_px=(w+e)/2-m,
                corner_depth_with_same_y_ruler_m={k:H*(q-p)/h for k,(_,p,q) in inp['alt'].items()},
                corner_own_reference_m={k:H*(q-p)/(p-r) for k,(r,p,q) in inp['alt'].items()})

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("inputs",type=Path,help="Directory of the four PNG sources specified in the plan.")
    ap.add_argument("-o",type=Path,default=Path("bracket_results.json"))
    args=ap.parse_args()
    result=dict(plan_sha256=sha(PLAN),slides=[read(args.inputs/d['file'],d) for d in RULES['views']])
    for r in result['slides']:
        print(r['file'], {k:np.round(v,2).tolist() for k,v in r['points_px'].items()},
              *[round(r[k],2) for k in ['implied_depth_from_segment_m','implied_depth_from_full_m',
                                        'shift_per_endpoint_to_match_px','pct_of_width_on_right']])
    args.o.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main()
