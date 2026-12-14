"""Check the period in the incident-side region on page 42 before inferring any scale.
A high-contrast bar is a property of the illustration. It need not model a particular slab.
"""
# Color and intensity repeat differently under sign reversal.
from pathlib import Path
import json
import argparse
import numpy as np

from napoli_sources import arrays,PDF,DOCUMENT
from zed_motion import measure,VIEWS,spans,LEVELS


def test(a):
    a=a.astype(float)
    rows=[]
    for name,l,r,u,v in [('left',80,120,528,639),('right',457,497,528,639),('middle',140,431,599,639)]:
        x2=(l+r)//2
        y2=(u+v)//2
        for part,x0,x1,y0,y1 in [('all',l,r,u,v),('left_half',l,x2,u,v),('right_half',x2,r,u,v),
                               ('first',l,r,u,y2),('last',l,r,y2,v)]:
            b=a[y0:y1,x0:x1,:]
            # Allow half-window failures. The two-period constraint alone can reject a short window.
            vals={}
            for z,channel,expected in zip([b.mean(2),b[:,:,0]-b[:,:,2]],VIEWS,[.466,.93]):
                result=measure(z,430)
                vals[channel]=dict(predicted=expected,matched=bool(result['passes'] and abs(result['mm']/expected-1)<=.1),
                                   **result)
            rows.append(dict(strip=name,part=part,bounds=[x0,y0,x1,y1],**vals))
    return rows

def outlines(a,level=.45):
    mask=a.mean(axis=2)<35
    parts=[]
    for start,end in spans(mask.mean(1)>level):
        if end-start<=22:continue
        l,r=max(spans(mask[start:end].mean(axis=0)>.75),key=lambda t:t[1]-t[0])
        parts.append([int(v) for v in (l,start,r,end)])
    assert len(parts)==4
    return parts


def profiles(a,dx,dy):
    b=np.array(outlines(a))
    widths=(b[:,2]-b[:,0])*50/dx
    edges=b[:,[1,3]].ravel()
    segments=np.diff(edges)*50/dy
    return dict(bar_pixels=b.tolist(),widths_mm=widths.tolist(),slab_gap_sequence_mm=segments.tolist(),
        end_width_ratio=float(widths[-1]/widths[0]),ratio_end_gap_first=float(segments[5]/segments[1]),
        crops_sensitive_at_top_or_bottom=bool(outlines(a,.43)!=outlines(a,.47)),
        width_ratio_limits_2px=[(int(b[-1,2]-b[-1,0])+u)/(int(b[0,2]-b[0,0])-u) for u in [-4,4]])


def compare(row):
    import csv
    import itertools
    # Survey strips run upward from above the chamber. Four bars could be either consecutive subset.
    with Path(__file__).with_name('zed_sections.csv').open() as f:
        survey=list(csv.DictReader(f))
    out={}
    for name,series in itertools.groupby(survey,key=lambda d:d['source']):
        z=np.array([[float(q['granite_below_m']),float(q['vertical_clearance_m'])] for q in series]).ravel()
        a=np.array(row['slab_gap_sequence_mm'])
        tests=[]
        for first in [0,2]:
            for rev in [False,True]:
                target=z[first:first+7]
                if rev:target=target[::-1]
                scale=float(a.dot(target)/a.dot(a))
                err=a*scale-target
                tests.append(dict(starts_at_stone_order_from_floor=1+first//2,reverse=rev,real_m_per_display_mm=scale,
                     rms_m=float(np.sqrt(np.mean(err**2))),max_abs_m=float(np.abs(err).max()),
                     largest_relative_difference=float(np.max(np.abs(err/target)))))
        out[name]=tests
    return out


def run(slide):
    images=arrays(slide,[259,260,261])
    dims=[[459,460],[451,453],[428,430]]
    bars=[profiles(a,*dim) for a,dim in zip(images,dims)]
    samples=test(images[-1])
    state=[all(p[k]['matched'] for k in VIEWS) for p in samples if p['part']=='all']
    return dict(source=PDF+'#page=42',sha256=DOCUMENT,plan='https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7681529268',
                panels=LEVELS,windows_width_height=dims,boxes=bars,section_sensitivity=[compare(b) for b in bars],
                high_readings=samples,joint_left_right_middle=state,
                limits=['The first still of the medium pane leaves all four obstacles clear. The left and right panes already show the input near the bottom. Read the widths independently of whether a wave clips a bar vertically.',
                   'The 50 mm axes are model units. Each of the three physical sections has five courses and five spaces. Try both senses and both consecutive sets of four, allowing an arbitrary vertical scale. Differences test a literal match, not whether an idealized model can have a pass band.',
                   'No frequency is identified by a spacing alone. The pattern may already include incident and reflected waves. Treat a failure of either primary spectral peak as a failed pair.',
                   'The half labels refer to the image columns. No cardinal directions are encoded in these panes.'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('slides',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    body=run(args.slides)
    args.out.write_text(json.dumps(body,indent=1,allow_nan=False)+'\n')
    print(body['joint_left_right_middle'])
