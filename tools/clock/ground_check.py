"""An independent color read and robustness checks on the Khufu plots.
analysis. This fits no registration, global factor or other free parameter.
"""
import argparse
from pathlib import Path
import hashlib,io,json,itertools
import numpy as np
from PIL import Image
import fitz
from scipy.ndimage import median_filter,gaussian_filter1d
from ground import PLAN,HERE,decode,summarize,AXIS,TABLE,HZ


def alternative(rgb,top,th):
    # Weighted subpixel centers, unlike the 14-unit median read in ground.py.
    pic=rgb.astype(float)
    h,w=pic.shape[:2]
    x=np.arange(w)
    y=np.arange(h)
    chroma=pic-np.sort(pic,axis=2)[:,:,-2:-1]
    wt=np.maximum(0,chroma-th)
    n=wt.sum(axis=0)
    log=np.log10(top)-np.sum(y[:,None,None]*wt,axis=0)/np.maximum(n,1)*np.log10(top*10)/(h-1)
    clean=(n.min(1)>0)&(x>=5)&(x<w-5)
    separation=(np.diff(np.sort(log),axis=1).min(1)*(h-1)/np.log10(10*top))
    contrast=np.abs(log[:,1]-log[:,2])
    spread=np.max(np.sqrt(np.abs(np.sum((y*y)[:,None,None]*wt,axis=0)/np.maximum(n,1)-
          (np.sum(y[:,None,None]*wt,axis=0)/np.maximum(n,1))**2)),1)
    # Keep only thin lines. Thicker marks are problematic at jumps.
    ok=clean&(separation>=3)&(spread<3.0)
    z=log[ok].copy()
    col=np.log10(10*top)/(h-1)
    red=n[:,0]>0
    curve=median_filter(np.interp(x,x[red],log[red,0]),size=3)
    return z,np.full(len(z),col),contrast[ok],curve


def models(a):
    r,b,c=a.T
    return dict(sum_power=np.sqrt(b*b+c*c),rms=np.sqrt((b*b+c*c)/2),mean=(b+c)/2,geometric=np.sqrt(b*c),maximum=np.maximum(b,c))


def fit(data):
    if not len(data):return dict(n=0)
    v=10**data
    pred=models(v)
    err={k:np.abs(v[:,0]/val-1) for k,val in pred.items()}
    return dict(n=len(data),median_relative={k:round(float(np.median(x)),6) for k,x in err.items()},
      closer_to_rms=int(np.sum(err['rms']<err['sum_power'])),
      median_relative_to_root_sum=round(float(np.median(v[:,0]/pred['sum_power'])),6))


def spectral_checks(rows,doc,th):
    local=[];columns=[];comp=[];slopes=[];curves=[]
    for panel in rows:
        n=int(panel['figure'])-5
        ref=PLAN['figures_5_to_11'][n]
        a=np.asarray(Image.open(io.BytesIO(doc.extract_image(ref)['image'])).convert('RGB'))
        l,t,r,b=panel['rect']
        data,offset,contrast,curve=alternative(a[t:b+1,l:r+1],panel['top'],th)
        local.append(dict(mp=panel['mp'],**fit(data)))
        columns.append(data);slopes.append(offset);comp.append(contrast);curves.append(curve)
    rgb=np.vstack(columns)
    dd=np.concatenate(slopes)
    con=np.concatenate(comp)
    # Move every red sample up by one pixel and both components down, and reverse.
    worst=[fit(rgb+sgn*dd[:,None]*np.array([1,-1,-1])) for sgn in (-1,+1)]
    return dict(threshold=th,all=fit(rgb),rows=local,one_pixel=worst,
        wide_component_split=fit(rgb[con>np.log10(1.4)]),
        clear_panels=sum(u['n']>=20 for u in local),
        clear_panels_closer=sum(u['n']>=20 and u['median_relative']['rms']<u['median_relative']['sum_power'] for u in local)),curves


def stress(curves):
    # Independent arm. Shift the X origin by up to 1 pixel without changing the log scale.
    full={};fine={}
    mask=(HZ>.11)&(HZ<9.6)
    high=(HZ>=3.35)&(HZ<=9.6)
    for s in (0,-1,1):
        a=np.array([np.interp(AXIS,np.linspace(-1,1,len(y))+s*2/(len(y)-1),y) for y in curves])
        full[s]=a[:,mask]
        fine[s]=(a-gaussian_filter1d(a,12,axis=1))[:,high]
    groups=[(8,9,10),(22,23,24),(26,27,28),(30,31,32)]
    def cmp(tr,dx,dy):
        n=0
        vals=[]
        for i,j in itertools.combinations(range(37),2):
            label=any(i+1 in g and j+1 in g for g in groups)
            vals.append((float(np.mean((tr[dx][i]-tr[dy][j])**2))**.5,i,j,label))
        hits=sorted(vals)[:12]
        return dict(dx=dx,dy=dy,in_closest_12=sum(k[3] for k in hits),
            max_inside=round(max(d for d,i,j,q in vals if q),6),
            min_outside=round(min(d for d,i,j,q in vals if not q),6))
    return {name:[cmp(u,dx,dy) for dx,dy in itertools.product((0,-1,1),repeat=2)] for name,u in [('full',full),('detail',fine)]}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('pdf',type=Path)
    p.add_argument('result',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    rows,tr,ratios,objects=decode(a.pdf)
    src=json.loads(a.result.read_text())
    again=summarize(rows,tr,ratios)
    assert json.loads(json.dumps(again))=={k:src[k] for k in again}
    # Check numerical Table 1 entries against the selectable text on p.6.
    doc=fitz.open(a.pdf)
    col=lambda x:[float(p[4]) for p in sorted(doc[5].get_text('words'),key=lambda p:p[1]) if abs(p[0]-x)<2 and 60<p[1]<495]
    assert col(159)==list(range(1,38)) and col(435)==TABLE and col(527)==PLAN['amplifications']
    assert len(again['pairs'])==666
    trials=[]
    for th in [10,5,20]:
        ratios,curves=spectral_checks(rows,doc,th)
        trials.append(dict(ratios=ratios,registration=stress(curves)))
        print('threshold',th,'all',ratios['all'],'wide',ratios['wide_component_split'])
    out=dict(pdf_sha256=PLAN['sha256'],source=PLAN['source'],input_sha256=hashlib.sha256(a.result.read_bytes()).hexdigest(),
      table_cells_checked=111,checks=trials,
      boundary='Distinct nearby columns are not independent observations. Legend and ratio averaging unknown. No claim of errors in original seismic data.')
    a.out.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()

