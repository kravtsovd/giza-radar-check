"""Measure visible line positions from the original PDF, with no external OCR.
Figures 20 through 23, pages 18 and 19 of https://doi.org/10.3390/rs14153828 .
Only coordinates and color counts are retained. Tick marks set each axis.
"""
import argparse
import hashlib
import json
from pathlib import Path

import fitz
import numpy as np

HERE=Path(__file__).resolve().parent
PDF='https://mdpi-res.com/d_attachment/remotesensing/remotesensing-14-03828/article_deploy/remotesensing-14-03828.pdf#page=18'
PAPER='7a89562293797f3525bf79ddaaa535e9f1f1afe025e0a37fc525cc59930a2bc3'
XREF={20:168,21:170,22:172,23:177}
OUT=HERE/'vesuvius_profiles.json'
# Plot edges x0, x1, y0, y1, row at zero, pixels per ordinate, x intercept, pixels per second, legend left right bottom.
A={'21a':(81,623,34,461,247.5,427/80,81.,542.,374,612,96),
   '21b':(725,1267,40,467,253.5,427/30,725.,542.,1018,1256,102),
   '21c':(1355,1897,40,467,40+15*427/25,427/25,1355.,542.,1722,1886,102),
   '23':(80,622,37,464,244.5,82.2,66.45,555.56,0,0,0)}
LEVELS=[32,18,74]


def masks(img,threshold):
    r,g,b=img.astype(int).transpose(2,0,1)
    # 21a contains yellow ink too. Only orange, not yellow, gets the SAR label.
    return {'blue':(b-r>threshold)&(b>g)&(g>r),
            'orange':(r-b>threshold)&(r-g>.53*(r-b))&(g>b),
            'yellow':(r-b>threshold)&(r-g<=.53*(r-b))&(g>b)&(r>g)}


def trace(pic,label,threshold):
    x0,x1,y0,y1,zero,scale,t0,ts,left,right,bottom=A[label]
    raw=pic[y0+1:y1,x0:x1+1].copy()
    if bottom:raw[:bottom-y0,left-x0:right-x0+1]=255
    res={}
    for color,mask in masks(raw,threshold).items():
        if color=='yellow' and label!='21a':continue
        xs=[]
        for col in mask.T:
            rows=np.flatnonzero(col)+y0+1
            if not len(rows):xs.append(None)
            else:xs.append([int(rows[0]),float(np.median(rows)),int(rows[-1])])
        res[color]=dict(columns=xs,ink=int(mask.sum()))
    return res


def spans(img,fig,threshold):
    x0,x1,limit,y0,y1,legend=((1336,1878,5000,37,464,104) if fig==20 else (1339,1881,1500,40,467,105))
    data=img[y0+1:y1,x0:x1+1].copy()
    data[:legend-y0]=255
    f=np.linspace(-limit,limit,x1-x0+1)
    out={}
    for name,mask in masks(data,threshold).items():
        if name=='yellow':continue
        ok=mask.any(axis=0)
        sub=(abs(f)>1000)&ok
        cols=np.flatnonzero(ok)
        out[name]=dict(x_first_last=[int(x0+cols[0]),int(x0+cols[-1])],hz_min_max=[round(float(f[cols[j]]),3) for j in [0,-1]],
                       columns=int(ok.sum()),columns_past_1000=int(sub.sum()),columns_past_50=int((ok&(abs(f)>50)).sum()))
    return dict(x_pixels=[x0,x1],hz=[-limit,limit],ignore_rows_below_index=legend,traces=out)


def run(pdf):
    assert hashlib.sha256(pdf.read_bytes()).hexdigest()==PAPER
    data={}
    hashes={}
    with fitz.open(pdf) as doc:
        for k,j in XREF.items():
            assert j in [t[0] for t in doc[17 if k<23 else 18].get_images()]
            pic=fitz.Pixmap(doc,j)
            raw=pic.samples
            hashes[str(k)]=hashlib.sha256(raw).hexdigest()
            data[k]=np.frombuffer(raw,'u1').reshape(pic.height,pic.width,3)
    cases={}
    for threshold in LEVELS:
        curves={k:trace(data[int(k[:2])],k,threshold) for k in A}
        curves['20c']=spans(data[20],20,threshold)
        curves['22c']=spans(data[22],22,threshold)
        cases[str(threshold)]=curves
    return dict(plan='https://github.com/kravtsovd/giza-radar-check/issues/15#issuecomment-7663413495',source=PDF,source_sha256=PAPER,raster_SHA256=hashes,
        axis_columns=['left','right','top','bottom','zero_y','pixels_per_unit','t0_x','pixels_per_s','legend_left','legend_right','legend_bottom'],
        axes=A,levels=LEVELS,cases=cases,notes=['Each occupied time column has top, median and bottom colored row. Missing columns are null.',
          'Read physical time from horizontal grid ticks. The visible left edge in Figure 23 is later than zero.',
          'All coordinates use the original raster. Box edges and legends are excluded. The spectral crops omit the upper legend band across the width.',
          'Overlapping ink and clipping can remove portions of a trace. The plotted vertical measure is marked Energy in pixels.'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pdf',type=Path,required=True)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    res=run(a.pdf)
    body=json.dumps(res,separators=(',',':'),allow_nan=False)+'\n'
    if a.check:assert json.loads(OUT.read_text())==json.loads(body)
    else:
        with OUT.open('x') as f:f.write(body)
    print(hashlib.sha256(body.encode()).hexdigest())
    for k,v in res['cases']['32'].items():
        print(k,{s:sum(x!=None for x in t['columns']) for s,t in v.items()} if 'traces' not in v else [f['hz_min_max'] for f in v['traces'].values()])
