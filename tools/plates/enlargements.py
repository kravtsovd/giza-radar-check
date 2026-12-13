"""Compare published detail panels with the corresponding parent areas on their native grids.
https://github.com/kravtsovd/giza-radar-check/issues/8#issuecomment-7669593443
No archive code is executed. The three crop revisions contain the same numerical inputs.
"""
from paired import HERE,digest,panels,independent_rgb,source
from repeat24 import checked_package
from decompose import parts,corr
from boundaries import boundaries,direct
from itertools import product
from pathlib import Path
from argparse import ArgumentParser
from collections import Counter
import numpy as np
import json

PLAN=HERE/'enlargements_plan.json'
assert digest(PLAN)=='a92e6f534e073aabfdd1e88d6183ae280c3c88af38f5109493c793cc1ec1b73f'
LABELS=('global','per_transition')
AXES=('vertical','horizontal')


def face(ax,lag):
    for p in ([18,22] if ax==0 else [52]):
        if abs(lag-p)<=1.:return str(p)
    return 'other'


def minimum(curve,window,scale,ax):
    lo,hi=window
    peak=np.argsort(curve[lo:hi+1])+lo
    j=int(peak[0])
    return dict(lag=j,mapped=j*scale,winner=face(ax,j*scale),score=float(curve[j]),
          runner_up=int(peak[1]),margin=float(curve[peak[1]]-curve[j]))


def readback(v,mask,ax,scale,full=False):
    if ax==1:v,mask=v.T,mask.T
    lo=round(3/scale) if ax==0 else 10
    primary=(lo,round(75/scale))
    reference=(round(2/scale),round((40 if ax==0 else 90)/scale))
    n=max(primary[1],reference[1])
    assert n<len(v)-1 and scale>0
    x,m,h=parts(v,mask)
    out={}
    for label,z in zip(LABELS,[x,h]):
        y=corr(z,z,n)
        r=y/y[0]
        assert np.isfinite(r).all() and abs(r).max()<1.000001
        main=minimum(r,primary,scale,ax)
        if full:
            other=minimum(r,reference,scale,ax)
            for j in (main['lag'],other['lag']):
                assert abs(r[j]-(z[j:]*z[:-j]).sum()/(z*z).sum())<1.e-11
            out[label]=dict(main=main,reference=other,limits=[primary,reference],values=r.tolist())
        else:out[label]=main['lag']
    return out


def combine(pick,kept,ax,scale,omit):
    key=AXES[ax]
    n=readback(pick,kept,ax,scale,True)
    test=[]
    if omit:
        for flip in (0,1):
            for v in np.array_split(np.arange(pick.shape[flip]),12):
                cut=kept.copy()
                if flip==0:cut[v]=False
                else:cut[:,v]=False
                test.append(dict(axis=AXES[flip],first=int(v[0]),last=int(v[-1]),
                                       **readback(pick,cut,ax,scale)))
        for name in LABELS:
            row=n[name]
            classes=[face(ax,t[name]*scale) for t in test]
            wins=Counter(classes)
            base=row['main']['winner']
            row.update(deletion_winners=wins,stable=bool(base!='other' and wins[base]>=20 and row['reference']['winner']==base),
                   exact_repeats=sum(t[name]==row['main']['lag'] for t in test))
    return dict(scale=scale,results=n,deletions=test)


def one_view(v,mask,sx,sy):
    results={AXES[ax]:combine(v,mask,ax,s,True) for ax,s in enumerate((sy,sx))}
    return dict(size=list(v.shape),valid=int(mask.sum()),**results)


def revisit(field):
    # check the whole plot independently of the enlarged panels.
    rec=json.loads((HERE/'boundaries.json').read_text())
    ans={}
    for ax in (0,1):
        x,m,h=parts(field['v'] if ax==0 else field['v'].T,field['valido'] if ax==0 else field['valido'].T)
        n=[40,90][ax]
        total=(x*x).sum()
        curves={k:(corr(a,b,n)/total).tolist() for k,a,b in [('HH',h,h),('HM',h,m),('MH',m,h),('MM',m,m)]}
        name='yx'[ax]
        spans=boundaries(curves)
        cases=direct(field,name,spans,curves)
        verified=rec[name]['regions']
        assert [r['lag'] for r in spans]==[r['lag'] for r in verified]
        assert np.max(abs(np.array([r['from'] for r in spans])-[r['from'] for r in verified]))<1.e-10
        checks=[]
        for fraction in sorted(set([0.,1.]+[r['from'] for r in spans])):
            y=x-fraction*m
            v=np.array([np.sum(y[k:]*y[:-k]) for k in range(2,n+1)])/(y*y).sum()
            idx=np.argsort(v)
            checks.append(dict(f=fraction,low=int(idx[0]+2),next=int(idx[1]+2),value=float(v[idx[0]]),margin=float(v[idx[1]]-v[idx[0]])))
            if 0<fraction<1:assert checks[-1]['margin']<1.e-10
        ans[name]=dict(spans=spans,direct=cases,endpoints=checks)
    return ans


def trial(ims,d,key):
    r=d['ritagli']['campi'][key]
    zoom,ok=independent_rgb(ims,r,int(key))
    reg=d['registro']['dettagli'][key]
    x0,y0,sx,sy=reg['x0_y0_sx_sy']
    width,height=reg['estensione']
    assert abs(width-zoom.shape[1]*sx)<1.e-6 and abs(height-zoom.shape[0]*sy)<1.e-6
    x,y,t,u=box=[round(v) for v in [x0,y0,x0+width,y0+height]]
    h=d['campo24']
    match=one_view(zoom,ok,sx,sy)
    for ax in (0,1):
        r0=match[AXES[ax]]['results']['per_transition']['main']
        public=d['trama'][key]['lag_'+'yx'[ax]+'_su24']
        assert abs(r0['mapped']-public)<1.e-8
    v,mask=h['v'],h['valido']
    parent=one_view(v[y:u,x:t],mask[y:u,x:t],1.,1.)
    checks={}
    for ax in (0,1):
        moved=[]
        for dx,dy in product([-2,0,2],repeat=2):
            sl=np.s_[y+dy:u+dy,x+dx:t+dx]
            test=readback(v[sl],mask[sl],ax,1.)
            moved.append(dict(dx=dx,dy=dy,**test))
            if (dx,dy)==(0,0):
                for k in LABELS:assert test[k]==parent[AXES[ax]]['results'][k]['main']['lag']
        checks[AXES[ax]]=moved
    return dict(crop=r,box=box,fit_on_held_pixels=reg['r_test'],transform=[x0,y0,sx,sy],
               detail=match,parent=parent,translations=checks)


def run(args):
    d=checked_package(args.package)
    ims=panels(args.journal)
    a=d['campo24']
    v,m=independent_rgb(ims,d['ritagli']['campi']['24'],24)
    prior=json.loads((HERE/'paired_results.json').read_text())
    assert np.array_equal(a['valido'],m)
    assert abs(abs(v-a['v']).mean()-prior['cross_check']['mean_difference'])<1.e-9
    out=dict(plan=digest(PLAN),code=digest(Path(__file__)),registration='registro.json',
             package_items=json.loads((HERE/'package24.json').read_text())['identical'],journal=digest(args.journal),
             sources=json.loads(PLAN.read_text()),whole=revisit(a),areas={})
    for key in ('25','26','27'):
        val=trial(ims,d,key)
        out['areas'][key]=val
        for name in ('detail','parent'):
            print(key,name,val['box'],[(round(q['main']['mapped'],2),q['stable'],q['deletion_winners']) for ax in AXES for q in val[name][ax]['results'].values()],flush=True)
    args.out.write_text(json.dumps(out,allow_nan=False,separators=(',',':'))+'\n')
    print(digest(args.out))


if __name__=='__main__':
    parser=ArgumentParser()
    for key in ['journal','package','out']:parser.add_argument('--'+key,type=Path,required=True)
    run(parser.parse_args())

