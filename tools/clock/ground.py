"""Read 37 printed curves in ELGabry et al., doi:10.1038/s41598-026-49962-6.
analysis. Figures are spectra of ratios, not displacements.
See ground_plan.json. Only numerical derivatives leave this script.
"""
import argparse, hashlib, io, itertools, json
from pathlib import Path
import fitz
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

HERE=Path(__file__).resolve().parent
PLAN=json.loads((HERE/'ground_plan.json').read_text())
SEEDS=PLAN['grid_guide']
TABLE=PLAN['frequency_Hz']
CAPTION=[PLAN['captions_by_number_Hz'].get(str(i+1),v) for i,v in enumerate(TABLE)]
AXIS=np.linspace(-1,1,801)
HZ=10**AXIS

def pick(a,c):
 return c+int(np.argmax(a))
def box(im,top,stop,lo,hi):
 gray=im.mean(axis=2)
 y=(255-gray[top:stop,lo+27:hi-27]).mean(axis=-1)
 y0=top+int(np.argmax(y[:100]))
 y1=top+int(np.argmax(y[round((stop-top)*.54):]))+round((stop-top)*.54)
 xx=(255-gray[y0+14:y1-14,:]).mean(axis=0)
 x0=pick(xx[lo-42:lo+43],lo-42)
 x1=pick(xx[hi-42:hi+43],hi-42)
 kw=(255-gray[top:stop,x0+2:x1-2]).mean(axis=-1)
 y0=top+int(np.argmax(kw[:100]))
 y1=top+int(np.argmax(kw[round((stop-top)*.54):]))+round((stop-top)*.54)
 return [x0,y0,x1,y1]

def grid_residuals(plate,top):
    gray=255-plate.mean(axis=-1)
    out=[]
    # Axes use different upper limits in Fig. 6. Reject a tenfold error here.
    for direction,darkness,targets in [
            ('x',gray[7:-7,:].mean(axis=0),np.log10(np.array([.2,.3,.4,.5,.6,.7,.8,.9,1,2,3,4,5,6,7,8,9])*10)/2),
            ('y',gray[:,7:-7].mean(axis=1),np.log10(top/np.array([.2,.3,.4,.5,.6,.7,.8,.9,1,2,3,4,5,6,7,8,9]))/np.log10(top*10))]:
        w=len(darkness)-1
        ticks=targets*w
        pk=find_peaks(darkness,distance=2,prominence=4)[0]
        d=(np.abs(pk[None,:]-ticks[:,None])).min(axis=1)
        # Missing grid segments can disappear under colored lines.
        out.append(dict(axis=direction,median_px=round(float(np.median(d)),3),
                        within_two=int((d<2).sum()),ticks=len(ticks)))
    return out


def extract(plate,top,c,thr,mode):
    p=plate.astype(float)
    h,w=p.shape[:2]
    y=np.arange(h)[:,None]
    x=np.linspace(-1,1,w)
    if c==3:
        # An unlabelled envelope persists even where colors touch.
        score=p.max(-1)-p.min(-1)
    else:
        score=p[:,:,c]-np.maximum(p[:,:,(c+1)%3],p[:,:,(c+2)%3])
    score=np.where((score>=thr)&(y>=3)&(y<h-3),score,0)
    ok=score.max(axis=0)>=thr
    if mode=='median':
        mid=((np.cumsum(score,axis=0)>=score.sum(0)/2).argmax(0))
    else:
        wt=score**2
        mid=(y*wt).sum(0)/np.maximum(wt.sum(0),1)
    logs=np.log10(top)-mid/(h-1)*np.log10(10*top)
    if not np.any(ok):
        raise ValueError("No colored samples")
    r=np.interp(AXIS,x[ok],logs[ok])
    return r,ok,logs


def peaks(trace,sig,pr):
    smooth=gaussian_filter1d(trace,sig)
    ix=find_peaks(smooth,prominence=pr)[0]
    ix=ix[(HZ[ix]>=.35)&(HZ[ix]<=3.25)]
    def pos(i):
        return [round(float(HZ[i]),4),round(float(10**smooth[i]),4)]
    return [pos(i) for i in ix]


def choose(p,f):
    if not p:return dict(first=None,strongest=None,nearest=None)
    return dict(first=p[0],strongest=max(p,key=lambda z:z[1]),nearest=min(p,key=lambda z:abs(z[0]-f)))


def read_panel(fig,a,rect,mp):
    x,y,r,b=rect
    pic=a[y:b+1,x:r+1]
    top=10 if fig=='6' else 50
    grid=grid_residuals(pic,top)
    t=TABLE[mp-1];cap=CAPTION[mp-1]
    variants=[];ratios=[]
    for thr,mode in [(14,'median'),(7,'squared'),(24,'median')]:
        ch=[extract(pic,top,c,thr,mode) for c in range(4)]
        tr,usable,lv=map(np.array,zip(*ch))
        # Exclude merged lines and image boundaries. Do not require any color order.
        sep=np.diff(np.sort(lv[:3],axis=0),axis=0).min(0)*(b-y)/np.log10(10*top)
        good=(usable[:3].all(0))&(sep>=3)
        good[:4]=False;good[-4:]=False
        rr=10**lv[0,good]/np.sqrt(10**(2*lv[1,good])+10**(2*lv[2,good]))
        if thr==14:
            primary=tr
            coverage=usable.mean(1)
            main=peaks(tr[0],4,.02)
            rms=rr
        ratios.append(dict(threshold=thr,n=int(good.sum()),median=round(float(np.median(rr)),4) if len(rr) else None))
        for i,c in enumerate(['combined','ns','ew','unlabelled']):
            for sig,pr in [(4,.02),(2,.01),(8,.04)]:
                p=peaks(tr[i],sig,pr)
                z=choose(p,t)
                variants.append(dict(color=c,threshold=thr,blur=sig,prominence=pr,
                                     **{k:v[0] if v else None for k,v in z.items()}))
    data=dict(mp=mp,figure=fig,rect=rect,top=top,grid=grid,
        table_Hz=t,caption_Hz=cap,amp=PLAN['amplifications'][mp-1],
        coverage=np.round(coverage,4).tolist(),ratios=ratios,peaks=main,
        **choose(main,t),nearest_caption=choose(main,cap)['nearest'],variants=variants)
    return data,primary,rms


def decode(src):
    assert hashlib.sha256(src.read_bytes()).hexdigest()==PLAN['sha256']
    doc=fitz.open(src)
    data=[];tr=[];ratios=[];objects=[]
    for i,(fig,plan) in enumerate(SEEDS.items()):
        ref=PLAN['figures_5_to_11'][i]
        blob=doc.extract_image(ref)['image']
        objects.append(dict(fig=fig,object=ref,sha256=hashlib.sha256(blob).hexdigest()))
        a=np.asarray(Image.open(io.BytesIO(blob)).convert('RGB'))
        for T,B,row in plan:
            for left,right in row:
                rect=box(a,T,B,left,right)
                v,curves,q=read_panel(fig,a,rect,len(data)+1)
                data.append(v);tr.append(curves);ratios.append(q)
    assert len(data)==len(TABLE)==len(CAPTION)==37
    return data,np.array(tr),ratios,objects

def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def summarize(d,tr,ratios):
    freq=np.array(TABLE)
    structure=np.array([i not in (3,4,5) for i in range(37)])
    band=(freq>=2)&(freq<=2.6)
    tab={}
    for name,mask in [('all',np.ones(37,dtype=bool)),('excluding_soil',structure),
                      ('band',band),('soil',~structure)]:
        tab[name]=dict(n=int(mask.sum()),in_band=int((band&mask).sum()),mean_Hz=round(float(freq[mask].mean()),6))
    tab['caption_discrepancies']=[r['mp'] for r in d if r['caption_Hz']!=r['table_Hz']]
    tab['window_s']=2048/100
    tab['bin_Hz']=100/2048
    tab['nyquist_Hz']=50
    readings=[]
    for j,template in enumerate(d[0]['variants']):
        for field in ('nearest','first','strongest'):
            obs=np.array([np.nan if m['variants'][j][field] is None else m['variants'][j][field] for m in d])
            err=np.abs(obs-freq)
            readings.append(dict(**{k:template[k] for k in ['color','threshold','blur','prominence']},rule=field,
                available=int(np.isfinite(obs).sum()),within_0125=int((err<=.125).sum()),
                within_025=int((err<=.25).sum()),band_within_025=int(((err<=.25)&band).sum()),
                in_kings_entrance_and_room=int((err[20:32]<=.25).sum()),
                in_relief=int((err[32:]<=.25).sum())))
    red=[r for r in readings if r['color']=='combined' and r['rule']=='nearest']
    main=[r for r in readings if r['color']=='combined' and r['blur']==4 and r['threshold']==14]
    accept=dict(estimates=main,red_nearest_025_range=[min(r['within_025'] for r in red),max(r['within_025'] for r in red)],
        primary_misses_025=[m['mp'] for m in d if not m['nearest'] or abs(m['nearest'][0]-m['table_Hz'])>.25],
        min_red_coverage=float(min(m['coverage'][0] for m in d)),
        worst_axis_median_error_px=max(s['median_px'] for m in d for s in m['grid']),
        sensitivity=readings)
    # Components averaged separately from the H/V ratio need not combine exactly.
    def stats(rr):
        return dict(n=len(rr),q10_q50_q90=np.round(np.quantile(rr,[.1,.5,.9]),5).tolist(),
            median_relative_error_vs_sum=round(float(np.median(np.abs(rr-1))),6),
            median_relative_error_vs_mean=round(float(np.median(np.abs(rr*np.sqrt(2)-1))),6),
            closer_to_mean=int((np.abs(rr*np.sqrt(2)-1)<np.abs(rr-1)).sum()))
    ratios_out=dict(column=stats(np.concatenate(ratios)),
        panel_medians=stats(np.array([np.median(r) for r in ratios if len(r)>=20])))
    # Compare all pairs independently in the peak band and the remaining high end.
    low=(HZ>=.35)&(HZ<=3.25)
    high=(HZ>=3.35)&(HZ<=9.6)
    whole=(HZ>=.11)&(HZ<=9.6)
    raw=tr[:,0]
    grain=raw-gaussian_filter1d(raw,12,axis=1)
    items=[('all',raw,whole),('peak_band',raw,low),('upper',raw,high),('upper_detail',grain,high),
           ('color_envelope',tr[:,3],whole)]
    pairs=[]
    for i,j in itertools.combinations(range(37),2):
        diffs={k:round(rms(mat[i,where]-mat[j,where]),7) for k,mat,where in items}
        cor=np.corrcoef(grain[i,high],grain[j,high])[0,1]
        pairs.append(dict(mp=[i+1,j+1],**diffs,detail_r=round(float(cor),6)))
    pairs.sort(key=lambda p:p['all'])
    # The largest gap observed near the top suggested these four triples.
    # This is a post-hoc description, not an independent test of replication.
    families=[(8,9,10),(22,23,24),(26,27,28),(30,31,32)]
    grouped=[r for r in pairs if any(set(r['mp'])<=set(v) for v in families)]
    others=[r for r in pairs if r not in grouped]
    order={}
    for k,_,_ in items:
        first=sorted(pairs,key=lambda p:p[k])[:len(grouped)]
        order[k]=dict(same_pairs_among_first_12=sum(r in grouped for r in first),
            maximum_in_groups=max(r[k] for r in grouped),minimum_outside=min(r[k] for r in others))
    order['detail_r']=dict(minimum_in_groups=min(r['detail_r'] for r in grouped),
                      maximum_outside=max(r['detail_r'] for r in others))
    cluster=np.array([i not in (9,10,23,24,27,28,31,32) for i in range(1,38)])
    grouped_result=dict(groups=families,order=order,weight_sensitivity_only=dict(band=int((cluster&structure&band).sum()),
         n=int((cluster&structure).sum()),mean_within_band_Hz=round(float(freq[cluster&band].mean()),6)))
    return dict(table=tab,readings=accept,ratio=ratios_out,similarity=grouped_result,pairs=pairs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pdf',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    d,tr,ratios,objects=decode(a.pdf)
    res=summarize(d,tr,ratios)
    res.update(objects=objects,panels=d,source=PLAN['source'],
      units='Differences are RMS log10(H/V). upper_detail subtracts Gaussian sigma 0.03 decades. Ratios assume colored components are amplitude ratios to V.',
      warnings=['Non-coincident instruments. No absolute displacement or kHz observation.',
                'Color overlap, line width and window averaging matter. Optimistic nearest is target-aided.',
                'Figure similarities require original records to interpret. No inference of identical raw data.'])
    for panel in d:del panel['variants']
    a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(res['table'],res['readings']['estimates'],res['similarity'],res['ratio'])


if __name__=='__main__':
    main()

