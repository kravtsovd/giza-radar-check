"""Audit Table 1 against all 37 H/V panels in ELGabry et al., 2026. No waveform recovery."""
from pathlib import Path
from argparse import ArgumentParser
import hashlib
import io
import json
import math

import fitz
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

HERE=Path(__file__).resolve().parent


def sha(b):return hashlib.sha256(b).hexdigest()


def read_table(pdf):
    # avoid OCR. The paper's table and caption keys use the same station IDs but disagree in some rows.
    values=pdf[5].get_text("words")
    def col(x):
        return sorted([(w[1],float(w[4])) for w in values if abs(w[0]-x)<2 and 60<w[1]<495])
    index=col(159)
    freq=col(435)
    amp=col(527)
    assert len(index)==len(freq)==len(amp)==37
    z=[]
    for i,((t,n),(a,hz),(b,am)) in enumerate(zip(index,freq,amp)):
        assert i+1==n and abs(t-a)<1 and abs(a-b)<1
        z.append(dict(mp=i+1,hz=hz,hv=am))
    return z


def yscale(rgb,y0,y1,fig):
    upper=10 if fig==6 else 50
    v=255.-np.median(rgb[:,8:-8].max(axis=-1),axis=1)
    a=max(range(max(0,y0-16),y0+18),key=lambda i:v[i])
    b=max(range(y1-17,y1+18),key=lambda i:v[i])
    grid={}; d=[]
    for target in [.3,1.,3.,10.]:
        y=b-(b-a)*np.log10(10*target)/np.log10(10*upper)
        top=max(range(max(0,round(y)-4),round(y)+5),key=lambda k:v[k])
        grid[str(target)]=dict(y=float(y),nearest=top,contrast=float(v[top]))
        d.append(abs(top-y))
    return dict(top=a,bottom=b,scale=[.1,upper],grid=grid,vertical_check_px=float(max(d)))


def line(rgb,axis,cut):
    top=axis['top'];bottom=axis['bottom']; high=axis['scale'][1]
    z=rgb[top+2:bottom-1].astype(float)
    if cut=='any':
        w=np.maximum(0,np.ptp(z,axis=2)-18)
    else:
        w=np.maximum(0,z[:,:,0]-np.maximum(z[:,:,1],z[:,:,2])-cut)
    count=w.sum(axis=0)
    has=count>0
    assert has.sum()>=8
    y=np.sum(w*np.arange(top+2,bottom-1)[:,None],axis=0)/np.maximum(1,count)
    log=-1.+(bottom-y)*np.log10(10*high)/(bottom-top)
    x=np.arange(len(y));freq=10.**np.linspace(-1,1,len(y))
    yhat=median_filter(np.interp(x,x[has],log[has]),size=3,mode='nearest')
    ids=x[has]
    distance=np.min(abs(x[:,None]-ids),axis=1)
    return x,freq,yhat,has,distance


def peaks(trace,f):
    x,hz,y,has,dist=trace
    lo=.4;hi=3.2
    scope=(hz>=lo)&(hz<=hi)
    selected=(hz>=lo)&(hz<=3)&(dist<=3)
    frac=float(has[scope].mean())
    def one(i,p=0.):
        return dict(hz=float(hz[i]),hv=float(10**y[i]),prom_log=float(p),gap_px=int(dist[i]))
    maxima,stats=find_peaks(y,prominence=0.)
    allpeaks=[one(i,p) for i,p in zip(maxima,stats['prominences']) if scope[i] and dist[i]<=3]
    visible=[r for r in allpeaks if r['prom_log']>=.03]
    strong=one(np.argmax(np.where(selected,y,-np.inf))) if np.any(selected) else None
    table_ix=int(np.argmin(abs(hz-f)))
    interp=(one(table_ix) if dist[table_ix]<=3 else None)
    def nearest(rows):
        return min(rows,key=lambda r:abs(r['hz']-f)) if rows else None
    chosen=nearest(visible)
    ok=frac>=.65
    return dict(coverage=frac,usable=ok,tallest=strong,at_table=interp,nearest_visible=chosen,nearest=nearest(allpeaks),
                local_matches=bool(ok and chosen and abs(chosen['hz']-f)<=.25),
                tallest_matches=bool(ok and strong and abs(strong['hz']-f)<=.25),peak_count=len(visible))


def audit(pdf_path):
    code,key=(HERE/'field-plan.sha256').read_text().split()
    data=(HERE/key).read_bytes()
    assert sha(data)==code
    cfg=json.loads(data)
    raw=pdf_path.read_bytes()
    assert sha(raw)==cfg['sha256']
    pdf=fitz.open(stream=raw,filetype="pdf")
    table=read_table(pdf)
    figures={}
    rows=[]
    for fig,_,y0,y1,boxes in cfg['axes']:
        if fig not in figures:
            src=pdf.extract_image(cfg['xrefs'][str(fig)])
            figures[fig]=np.array(Image.open(io.BytesIO(src['image'])).convert('RGB'))
        img=figures[fig]
        for left,right in boxes:
            rgb=img[:,left:right+1]
            axis=yscale(rgb,y0,y1,fig)
            row=table[len(rows)]
            caption=cfg['caption_corrections_hz'].get(str(row['mp']),row['hz'])
            estimates={}
            for threshold in (12,6,24,'any'):
                z=line(rgb,axis,threshold)
                out=peaks(z,row['hz'])
                if caption!=row['hz']:
                    out['caption_peak']=peaks(z,caption)['nearest_visible']
                    out['at_caption']=peaks(z,caption)['at_table']
                estimates[str(threshold)]=out
            rows.append(dict(**row,figure=fig,caption_hz=caption,x=[left,right],axis=axis,estimates=estimates))
    assert len(rows)==len(table)
    def summary(k):
        values=[r['estimates'][k] for r in rows]
        return dict(n=len(rows),eligible=sum(a['usable'] for a in values),
            tallest=sum(a['tallest_matches'] for a in values),near_peak=sum(a['local_matches'] for a in values),
            ineligible=[r['mp'] for r in rows if not r['estimates'][k]['usable']],
            missed=[r['mp'] for r in rows if r['estimates'][k]['usable'] and not r['estimates'][k]['local_matches']])
    groups={}
    for name,start,end in [('descending',1,3),('ground',4,6),('outer',7,10),('al_mamun',11,13),
        ('queen_with_entrance',14,20),('king_with_entrance',21,32),('relieving',33,37),
        ('all',1,37),('without_ground',7,37),('inner_15_37',15,37)]:
        f=[r['hz'] for r in rows if start<=r['mp']<=end]
        groups[name]=dict(start=start,end=end,mean_hz=float(np.mean(f)),median_hz=float(np.median(f)),range_hz=[min(f),max(f)])
    return dict(plan=code,source=cfg['doi'],code=sha(Path(__file__).read_bytes()),
                table_caption_conflicts=[r['mp'] for r in rows if r['hz']!=r['caption_hz']],
                max_vertical_displacement_px=max(r['axis']['vertical_check_px'] for r in rows),
                table_2_to_2p6=[r['mp'] for r in rows if 2<=r['hz']<=2.6],
                groups=groups,summary={str(k):summary(str(k)) for k in [12,6,24,'any']},stations=rows)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--pdf',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    result=audit(args.pdf)
    print(result['summary'],result['max_vertical_displacement_px'])
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

