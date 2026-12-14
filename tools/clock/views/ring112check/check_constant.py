#!/usr/bin/env python3
"""Independent finite-difference and time-variation checks for fixed reflectors."""
import argparse
import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np

from check_ring import load_geometry, motion_angles, path, position, reference_grid, source

C=299792458.
RADII=(.001,.01,.1,1.,10.)
ERRORS=(0.,.0001)
BUDGETS=(1.,10.,100.)
LAGS=(1,2,4,8,16,32,64,128)
NODES=(9,17,25,33,41,49,65)
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7689071251'


def geometry_steps(rays,h):
    data=[]
    for ray in rays:
        r=np.linalg.norm(ray,axis=1)
        u=ray/r[:,None]
        du=u[h:]-u[:-h]
        d=np.linalg.norm(ray[h:]-ray[:-h],axis=1)
        lo=np.minimum(r[h:],r[:-h])
        data.append((du,d,lo))
    return data


def phase_caps(steps,r,k):
    first, second, strict_remainder = 0.,0.,0.
    dsum=np.zeros_like(steps[0][0])
    count=len(steps)
    for du,d,lo in steps:
        z=lo-1e-7-r
        # Overestimate each endpoint chord and reduce the range denominator.
        assert min(z)>0
        first+=r*(np.linalg.norm(du,axis=1)+1e-12)+r*r/(2*z)
        second+=r*(d+1e-8)/z
        strict_remainder+=r*r*(d+1e-8)/(z*z)
        dsum+=du
    tight=r*(np.linalg.norm(dsum,axis=1)+count*1e-12)+strict_remainder
    basic=k*np.minimum(first,second)
    return basic,k*np.minimum(np.minimum(first,second),tight),int((first<second).sum())


def comparison(chord,cap,eps):
    remain=np.maximum(chord-2*eps-1e-10,0.)
    ratio=remain/cap
    peak=int(np.argmax(ratio))
    return dict(pair=float(ratio[peak]),pulse=peak,total=float(remain.sum()/cap.sum()),
                tv={str(int(a)):float(np.maximum(remain-a*cap,0.).sum()) for a in BUDGETS})


def evaluate_lags(rays,L,k):
    # Disjoint intervals at a selected lag certify a stronger TV floor.
    result={str(r):{str(e):dict(pair=(0.,None),tv={str(int(a)):(0.,None) for a in BUDGETS})
                    for e in ERRORS} for r in RADII}
    for m in LAGS:
        chord=2*abs(np.sin((k/2)*(L[m:]-L[:-m])))
        geo=geometry_steps(rays,m)
        for r in RADII:
            _,q,_=phase_caps(geo,r,k)
            for e in ERRORS:
                dst=result[str(r)][str(e)]
                delta=np.maximum(chord-2*e-1e-10,0.)
                pair=float(np.max(delta/q))
                if pair>dst['pair'][0]:
                    dst['pair']=(pair,m)
                for a in BUDGETS:
                    shortage=np.maximum(delta-a*q,0.)
                    # Each residue class is a family of disjoint consecutive intervals.
                    counts=np.bincount(np.arange(len(q))%m,weights=shortage,minlength=m)
                    best=int(np.argmax(counts))
                    key=str(int(a))
                    if counts[best]>dst['tv'][key][0]:
                        dst['tv'][key]=(float(counts[best]),[m,best])
    return result


def ring_variation(angles,N):
    node=np.arange(N)*2*math.pi/N
    m=(N-1)//2
    derivative_bound=math.sqrt(N*m*(m+1)/3)
    analytic=derivative_bound*np.abs(np.diff(angles)).sum()
    variation, largest = 0.,0.
    lowest, highest = 1.,0.
    previous = None
    for start in range(0,len(angles),512):
        current=angles[start:start+512]
        reduced=np.arctan2(np.sin(current),np.cos(current))
        z=(reduced[:,None]-node+math.pi)%(2*math.pi)-math.pi
        weights=np.sinc(N*z/(2*math.pi))/np.sinc(z/(2*math.pi))
        lowest=min(lowest,float(weights.min()))
        highest=max(highest,float(weights.max()))
        if previous is not None:
            step=float(np.abs(weights[0]-previous).sum())
            variation+=step
            largest=max(largest,step)
        changes=np.abs(np.diff(weights,axis=0)).sum(axis=1)
        variation+=float(changes.sum())
        largest=max(largest,float(max(changes,default=0.)))
        previous=weights[-1].copy()
    assert variation<=analytic
    return dict(N=N,min_positive_gain=lowest+1/3,max_positive_gain=highest+1/3,
                l1_time_variation=variation,maximum_l1_step=largest,
                derivative_tv_upper=float(analytic),sum_positive=1+N/3,
                square_sum_positive=1+2/3+N/9)


def check_geometry_rounding(rays,i,h):
    result=[]
    with mp.workdps(52):
        for ray in rays:
            u,v=(mp.matrix(ray[j].tolist()) for j in (i,i+h))
            d=mp.norm(u-v)
            lo=min(mp.norm(u),mp.norm(v))
            s=mp.norm(u/mp.norm(u)-v/mp.norm(v))
            actual=[d,s,lo]
            u,v=ray[i],ray[i+h]
            a,b=np.linalg.norm(u),np.linalg.norm(v)
            approx=[np.linalg.norm(u-v),np.linalg.norm(u/a-v/b),min(a,b)]
            margins=[float(x-y) if j<2 else float(y-x) for j,(x,y) in enumerate(zip(actual,approx))]
            assert all(x<z for x,z in zip(margins,[1e-8,1e-12,1e-7]))
            result.append(margins)
    return list(map(max,zip(*result)))


def stress_geometries():
    gen=np.random.default_rng(122)
    n=4096
    shape=(n,3)
    u=gen.normal(size=shape)
    u=u/np.linalg.norm(u,axis=1)[:,None]
    vec=gen.normal(size=shape)
    displacement=10**gen.uniform(-8,4,size=n)
    v=u*(1000+gen.uniform(0,1000,size=n))[:,None]
    w=v+vec*displacement[:,None]
    keep=(np.linalg.norm(w,axis=1)>101)
    v,w=v[keep],w[keep]
    x=gen.normal(size=v.shape)
    x=x/np.linalg.norm(x,axis=1)[:,None]*10.
    rr=np.array([v,w])
    lengths=np.linalg.norm(rr,axis=-1)
    correction=(np.sum(x*x,axis=1)-2*np.sum(rr*x,axis=-1))
    P=correction/(np.sqrt(lengths*lengths+correction)+lengths)
    phase=np.abs(P[0]-P[1])
    steps=[(w/lengths[1,:,None]-v/lengths[0,:,None],np.linalg.norm(v-w,axis=1),
            lengths.min(axis=0))]
    b,q,_=phase_caps(steps,10.,1.)
    assert max(phase-q)<1e-12 and max(phase-b)<1e-12
    return dict(cases=len(phase),maximum_fraction_of_sharper_bound=float(max(phase/q)))


def audit(work,config):
    report=json.loads((work/'independent_constant.json').read_text())
    assert report['plan']==PLAN
    reference={(r['block'][0],r['block'][1],r['id'],r['mm']):r for r in report['rows']}
    split=json.loads((work/'independent_split.json').read_text())
    cfg=json.loads(config.read_text())
    known={v[0]:v[1:] for v in cfg['known']}
    cache={}
    results=[]
    for key in dict.fromkeys(r['block'] for r in split['rows']):
        image=json.loads((work/(key+'.json')).read_text())
        uri=image['source']
        if uri not in cache:
            cache[uri]=source(uri)
        g=load_geometry(cache[uri],image)
        sites,xyz,ky=reference_grid(g,image,cfg)
        k=2*math.pi*g['fc']/C
        for row in (r for r in split['rows'] if r['block']==key):
            name=row['id']
            east,north,_=known[name]
            ix=np.argmin(abs(sites-east))
            iy=np.argmin(abs(sites-north))
            a=motion_angles(g,xyz[iy*len(sites)+ix],ky,row['nominal_depth_m'])
            center=position(image,g,row['rc'])
            rays=[g[b]-center for b in ('tx','rx')]
            axes=np.stack([g['rg'],g['az']])
            rows=[ring_variation(a,N) for N in NODES]
            steps=geometry_steps(rays,1)
            data=dict(block=key,site=name,center_frequency_hz=g['fc'],source=uri,
                      pvp_sha256=g['pvp_sha256'],positive_rings=rows,results={})
            for mm in (1,10):
                old=reference[(key.split('_')[0],int(key.split('_')[1]),name,mm)]
                assert old['f_Hz']==g['fc']
                L=path(a[:,None],axes,[p[:,None,:] for p in rays],mm/1000.).ravel()
                z=2*np.abs(np.sin(k*np.diff(L)/2))
                table=[]
                compare=[]
                used=set()
                for ri,r in enumerate(RADII):
                    basic,tight,first=phase_caps(steps,r,k)
                    for ei,e in enumerate(ERRORS):
                        alt=comparison(z,basic,e)
                        better=comparison(z,tight,e)
                        ref=old['limits'][ei][ri]
                        err=max(abs(alt['pair']/ref['amplitude_pair']-1),
                                abs(alt['total']/ref['amplitude_sum']-1))
                        diff=max(abs(alt['tv'][a]-ref['required_coefficient_variation'][a]) for a in alt['tv'])
                        assert err<1e-6 and diff<1e-5
                        used.add(alt['pulse'])
                        compare.append((err,diff))
                        table.append(dict(radius_m=r,epsilon=e,original=alt,tighter=better,
                                          pairs_where_first_formula_smaller=first))
                N=25 if mm==1 else 49
                ring=next(v for v in rows if v['N']==N)
                assert abs(ring['l1_time_variation']/old['floor']['coefficient_variation']-1)<1e-6
                margins=[check_geometry_rounding(rays,i,1) for i in used]
                extra=evaluate_lags(rays,L,k)
                # Cross-check a single carrier shared by dates, beyond the block-centered plan.
                k_global=2*math.pi*9.60e9/C
                global_z=2*np.abs(np.sin(k_global*np.diff(L)/2))
                same_f=[]
                for r in RADII:
                    q,_,_=phase_caps(steps,r,k_global)
                    same_f.append(comparison(global_z,q,.0001)['pair'])
                far,unit,low=list(map(max,zip(*margins)))
                data['results'][str(mm)]=dict(
                    table=table,max_relative_gain_bound_difference=max(x[0] for x in compare),
                    max_absolute_variation_bound_difference=max(x[1] for x in compare),alternative_lags=extra,
                    pair_bound_uniform_9p60_GHz=same_f,
                    checked_rounding_pairs=len(used),
                    maximum_rounding_error_in_required_direction=dict(
                        separation_m=far,unit_ray_chord=unit,range_m=low))
            results.append(data)
    return dict(plan=PLAN,stress=stress_geometries(),rows=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--plan',type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(audit(a.work,a.plan),indent=2,allow_nan=False))
