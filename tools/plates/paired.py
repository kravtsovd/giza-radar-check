"""Crossed analysis of Fig. 24b. See paired_plan.json for the named public inputs.

No code from the independent ZIP is loaded. These historical calculations extend the edge correction to 25-27. See palette_cross.py for the Lab fields. Only numeric arrays, polynomial
coordinates, registration data and reference tables are parsed.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import io
import csv
from zipfile import ZipFile
from itertools import product
from scipy import fft
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree
from section import HERE, digest, PLAN, panels, valid_mask, decode, np, json


def source():
    seal,name=(HERE/'paired_plan.sha256').read_text().split()
    if digest(HERE/name)!=seal:
        raise ValueError('Comparison definitions changed')
    return seal,json.loads((HERE/name).read_text())


def pack(p):
    if digest(p)!=source()[1]['package_sha256']:
        raise ValueError('Different comparison file')
    out={}
    with ZipFile(p) as f:
        for k in ('campo24','integrata'):
            buf=io.BytesIO(f.read(k+'.npz'))
            with np.load(buf,allow_pickle=False) as ds:
                out[k]={q:ds[q] for q in ds.files}
            assert all(v.shape==(901,1009) for v in out[k].values())
        for k in ('registro','poligoni','ritagli','trama'):
            out[k]=json.loads(f.read(k+'.json'))
        out['vani']=list(csv.DictReader(io.StringIO(f.read('vani.csv').decode())))
    return out


def guides(shape):
    # narrow intersecting guides at two corners of the printed drawing.
    y,x=np.indices(shape)
    return [((abs(x-u)<4)&(y<v+4))|((abs(y-v)<4)&(x<u+4)) for u,v in ((229,329),(637,695))]


def independent_rgb(im,rect,fid,lookup=None):
    # Use the journal stream decoded by MuPDF. Compare its field to the independent JPEG reader.
    raw=im[24][179:1084,2606:2633]
    lut=np.median(raw,axis=1)[::-1].copy()
    lut[:4]=lut[4]
    lut[-3:]=lut[-4]
    x,y,t,u=rect
    img=im[fid][y:u,x:t]
    error,j=(lookup(lut,img) if lookup is not None else cKDTree(lut).query(img,workers=1))
    value=j.astype(float)/(len(lut)-1)
    y,x=np.indices(error.shape)
    reject=(np.minimum(y,error.shape[0]-1-y)<5)|(np.minimum(x,error.shape[1]-1-x)<5)
    if fid==24:
        for u,v,w,h in ((322,244,253,169),(389,375,291,192),(348,460,401,266)):
            dx=abs(x-u-w/2)-w/2
            dy=abs(y-v-h/2)-h/2
            reject|=(dx<6)&(dy<6)&((dx>-6)|(dy>-6))
        for u,v in ((354,291),(417,529),(379,682)):
            reject|=(abs(x-u)<24)&(abs(y-v)<36)
        for g in guides(error.shape):reject|=g
    elif fid==27:
        r,g,b=img.transpose(2,0,1)
        err=((r>200)&(g<90)&(b<100)&(x<640))|((r>200)&(g>200)&(b<60)&(x<640))|((r>220)&(g>220)&(b>220))
        reject|=binary_dilation(err,iterations=2)
    return value.astype('f'),(~reject)&(error<=30)


def curves(a,mask,step,mean,n,verify=False):
    # Two denominators on identical displacement products. Sum directly for a separate check.
    m=mask[:-step]&mask[step:]
    for k in range(1,step):
        m&=mask[k:k+len(m)]
    a=np.asarray(a,dtype=np.float64)
    x=a[step:]-a[:-step]
    if mean=='per_transition':
        mu=(x*m).sum(1,keepdims=True)/m.sum(1,keepdims=True).clip(min=1)
    else:
        mu=x[m].mean()
    x=(x-mu)*m
    length=fft.next_fast_len(len(x)+n+1)
    def ft(v):
        return fft.rfft(v,n=length,axis=0,workers=1)
    def inv(u):
        return fft.irfft(u.sum(axis=1),n=length,workers=1)
    c=inv(abs(ft(x))**2)
    z=inv(ft(x*x)*ft(m.astype(float)).conj())
    lag=np.arange(1,n+1)
    den=np.sqrt(z[lag]*z[-lag])
    assert (den>0).all()
    results={'pairs':c[lag]/den,'zero':c[lag]/c[0]}
    if verify:
        for k in (18,19,21,22,52):
            if k>n:continue
            good=m[k:]&m[:-k]
            u=x[k:][good]
            v=x[:-k][good]
            direct=np.sum(u*v)
            alt=direct/np.sqrt((u*u).sum()*(v*v).sum())
            assert abs(alt-results['pairs'][k-1])<1.e-9,(k,alt,results['pairs'][k-1])
            assert abs(direct/(x*x).sum()-results['zero'][k-1])<1.e-9
    return results


def score(a,ok,step=1,mean='global',axis=0,verify=False,window=None):
    if axis==1:a,ok=a.T,ok.T
    lo,hi=(window or ((2,40) if axis==0 else (2,90)))
    series=curves(a,ok,step,mean,hi,verify)
    def describe(x):
        k=int(x[lo-1:hi].argmin())+lo
        return dict(lag=k,minimum=float(x[k-1]),coeffs_lag_1_on=x.tolist())
    return {name:describe(x) for name,x in series.items()}


def detail(images,data,lookup=None):
    out={}
    for fid in (25,26,27):
        k=str(fid)
        box=data['ritagli']['campi'][k]
        val,m=independent_rgb(images,box,fid,lookup)
        sx,sy=data['registro']['dettagli'][k]['x0_y0_sx_sy'][2:]
        row={}
        for key,axis,scale,left in (('horizontal',1,sx,10),('vertical',0,sy,round(3/sy))):
            r=score(val,m,mean='per_transition',axis=axis,window=(left,round(75/scale)))['zero']
            row[key]=dict(detail_px=r['lag'],main_px=r['lag']*scale,reported_px=data['trama'][k]['lag_'+('x' if axis else 'y')+'_su24'],
                          coefficient=r['minimum'],scale=scale)
        out[k]=row
    return out


def test(images,data,lookup=None):
    c=data['campo24']
    r=source()[1]['crop_xyxy_end_excluded']
    assert data['ritagli']['campi']['24']==r
    x,y,t,u=r
    assert PLAN['rectangles']['24']==[x,y,t-1,u-1]
    img=images[24][y:u,x:t]
    a,err=decode(img,images[24],PLAN['bar'],lookup)
    m=valid_mask(24,err)
    b,n=c['v'],c['valido']
    assert b.shape==n.shape==a.shape==m.shape
    jv,jm=independent_rgb(images,r,24,lookup)
    comparable=(m&n)
    assert comparable.any()
    result=dict(removed={'original':float(1-m.mean()),'independent':float(1-n.mean()),'union':float(1-comparable.mean()),
                         'difference_cells':int(np.sum(n!=m))},
                cross_check={'different_mask_cells':int(np.sum(n!=jm)), 'pixels_different':int(np.sum(jv!=b)),
                             'mean_difference':float(abs(jv-b).mean()),
                             'common_field_r':float(np.corrcoef(a[comparable],b[comparable])[0,1])})
    masks={'original':m,'independent':n}
    trial={}
    for label,mask,center,axis in product(masks,masks,['global','per_transition'],[0,1]):
        val={'original':a,'independent':b}[label]
        key='-'.join([label,mask,center,'x' if axis else 'y'])
        trial[key]=score(val,masks[mask],mean=center,axis=axis,verify=True)
    result['factors']=trial
    g1,g2=guides(n.shape)
    checks={'no_mask':np.ones_like(m),'common_cells':m&n,'remove_guide_1':m&~g1,'remove_guide_2':m&~g2,'remove_both_guides':m&~g1&~g2}
    result['mask_checks']={k:dict(removed=float(1-mask.mean()),original=score(a,mask)['pairs'],independent=score(b,mask,mean='per_transition')['zero'])
                           for k,mask in checks.items()}
    result['steps']={}
    for label,mask,center,norm,val in [('original',m,'global','pairs',a),('independent',n,'per_transition','zero',b),
                                        ('original_both_guides',m&~g1&~g2,'global','pairs',a)]:
        result['steps'][label]={str(k):score(val,mask,k,center)[norm] for k in (1,3,5)}
    result['color']={key:score(img[...,i].astype(float),m&n)['pairs'] for i,key in enumerate('RGB')}
    result['raw_subsets']={}
    for key,sel in {'top':np.s_[:450,:],'bottom':np.s_[450:,:],'left':np.s_[:,:504],'right':np.s_[:,504:],
                    'no_guide_rectangle':np.s_[12:889,755:990]}.items():
        result['raw_subsets'][key]=dict(original=score(a[sel],m[sel])['pairs'],independent=score(b[sel],n[sel],mean='per_transition')['zero'])
    result['same_figure_enlargements']=detail(images,data,lookup)
    return result


def main():
    ap=argparse.ArgumentParser()
    for k in ['package','journal','out']:ap.add_argument('--'+k,type=Path,required=True)
    args=ap.parse_args()
    sig,_=source()
    a=pack(args.package)
    out=test(panels(args.journal),a)
    out.update(plan=sig,script=digest(Path(__file__)),library=digest(HERE/'section.py'))
    args.out.write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    print(out['removed'],out['cross_check'])
    for label,v in out['factors'].items():
        if not label.endswith('-y'):continue
        print(label,[(r['lag'],round(r['minimum'],5)) for r in v.values()])
    for k,v in out['mask_checks'].items():print(k,*[(e['lag'],round(e['minimum'],4)) for e in (v['original'],v['independent'])])
    print(out['same_figure_enlargements'])

if __name__=='__main__':
    main()
