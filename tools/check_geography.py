"""Independent check of the spatial contrasts and residual rank comparisons.

Sources: spatial_plan.json in ../tools/validation, signed reports in
../data/signed/validation and dates in https://github.com/kravtsovd/giza-radar-check/issues/2.
The forecast is not changed or refitted. No matrix product or projection matrix.
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata,spearmanr
from check_survey import DATA,SIGNED,METHODS,OFFSETS,digest,verify,read,shuffles



def inverse(lat1,lon1,lat2,lon2):
    """Vincenty's inverse on WGS84. All locations here are within a few km."""
    # independent of the geodesic library used to construct the checks.
    f=1/298.257223563
    a=6378137.
    b=a*(1.-f)
    u,v=[np.arctan((1.-f)*np.tan(np.radians(q))) for q in [lat1,lat2]]
    i,j=np.cos(u),np.sin(u)
    k,l=np.cos(v),np.sin(v)
    m=np.radians(lon2-lon1)
    p=m
    for _ in range(12):
        x=k*np.sin(p)
        y=i*l-j*k*np.cos(p)
        sn=np.hypot(x,y)
        cs=j*l+i*k*np.cos(p)
        s=np.arctan2(sn,cs)
        t=i*k*np.sin(p)/np.where(sn>0,sn,1.)
        r=1-t*t
        z=cs-2*j*l/np.where(r>0,r,1.)
        C=f/16*r*(4+f*(4-3*r))
        next_p=m+(1-C)*f*t*(s+C*sn*(z+C*cs*(2*z*z-1)))
        if np.max(abs(next_p-p))<1.e-18:break
        p=next_p
    else:raise ValueError('longitude convergence')
    w=r*(a*a-b*b)/(b*b)
    A=1+w/16384*(4096+w*(-768+w*(320-175*w)))
    B=w/1024*(256+w*(-128+w*(74-47*w)))
    diff=B*sn*(z+B/4*(cs*(2*z*z-1)-B/6*z*(4*sn*sn-3)*(4*z*z-3)))
    return b*A*(s-diff),np.arctan2(x,y)


def residual(v,axis):
    out=v.copy()
    for col in axis:
        out-=np.sum(out*col,axis=-1,keepdims=True)*col
    return out


def unit(z):
    length=np.sqrt(np.sum(z*z,axis=-1,keepdims=True))
    verify(np.min(length)>1.e-12,'nondegenerate')
    return z/length


def predictors(site,depth,groups):
    lat,lon=site.T
    distance,az=inverse(np.mean(lat),np.mean(lon),lat,lon)
    d,_=inverse(lat[:,None],lon[:,None],lat,lon)
    selected={}
    out={}
    for gap in [0.,16.]:
        pred=[]
        used=[]
        for i,current in enumerate(groups):
            v={}
            for k,g in enumerate(groups):
                if g==current:continue
                v[g]=min(v.get(g,np.inf),d[i,k])
            order=sorted((s,g) for g,s in v.items() if s>gap)
            verify(len(order)>5 and order[4][0]<order[5][0],'ties')
            row=[g for _,g in order[:5]]
            pred.append(float(np.median([np.median(depth[groups==g]) for g in row])))
            used.append(row)
        key='nearest_five'+('_beyond_16m' if gap else '')
        out[key]=np.asarray(pred)
        selected[key]=used
    return d,[distance*np.sin(az),distance*np.cos(az)],out,selected


def calculate(name,y,g,areas,idx,layout):
    path=SIGNED/name/'spatial.json'
    registered=read(path)
    doc=read(SIGNED/name/'forecast.json')
    positions=read(DATA/name/'locations.json')
    xyz=np.asarray(positions['terrain_lat_lon_hae']).reshape(3,80,3)
    np.testing.assert_array_equal(xyz[0,:,:2],layout)
    distances,axes,other,reference=predictors(layout,y,g)
    h=np.asarray(positions['dsm_geoid']).reshape(3,80,2)[0,:,0]
    estimators={k:np.array([25. if r['predicted_m']['open'] is None else r['predicted_m']['open']
                            for r in doc['records'][k]]) for k in OFFSETS}
    all_vs={}
    for variant,x in (estimators|other).items():
        expected=registered['isolated']['all'][variant]
        diff=abs(x-y)
        points=int((diff<=3.).sum())
        balance=float(np.mean([np.mean(diff[g==k]) for k in sorted(set(g))]))
        stats=dict(balanced_mae_m=balance,mae_m=float(diff.mean()),hit_share=points/len(y),spearman=float(spearmanr(x,y)[0]))
        for k,t in stats.items():verify(abs(t-expected[k])<1.e-11,(variant,k))
        all_vs[variant]=dict(hits=points,**stats)
    separated=((distances>16)|np.eye(len(y),dtype=bool)).all(axis=1)
    verify(int(separated.sum())==registered['isolated']['alone']['n'],'disjoint')
    axes=[(areas==v).astype(float) for v in sorted(set(areas))]+axes+[h]
    directions=[]
    for col in axes:
        v=residual(col,directions)
        directions.append(unit(residual(v,directions)))
    hits={}
    for n,label in [(4,'areas_and_plane'),(5,'areas_plane_and_surface')]:
        record=registered['residual_ranks']['checks'][label]
        basis=directions[:n]
        verify(record['rank']==n,'rank')
        actual=rankdata(y)
        array=unit(residual(np.concatenate((actual[None,:],actual[idx]),axis=0),basis))
        runs={}
        for key,estimate in estimators.items():
            rx=unit(residual(rankdata(estimate),basis))
            score=np.sum(array*rx,axis=1)
            count=int(np.sum(score[1:]>=score[0]-1.e-12))
            expected=record['scores'][key]
            verify(np.isfinite(score).all() and np.max(abs(score))<1.,'range')
            verify(abs(score[0]-expected['partial_spearman'])<1.e-10 and count==expected['equal_or_larger'],(label,name,key,count))
            runs[key]=dict(partial=float(score[0]),exceed=count,reported=expected['partial_spearman'])
        hits[label]=runs
    return dict(report=digest(path),spatial_scores=all_vs,rank_tests=hits,
                alone=int(separated.sum()),references=reference,nearest_medians={k:x.tolist() for k,x in other.items()})

def main():
    targets=sorted(read(DATA/'targets.json')['targets'],key=lambda t:t['id'])
    ids=[t['id'] for t in targets]
    groups=np.array([t['building_group'] for t in targets])
    layout=np.array([[t['lat'],t['lon']] for t in targets])
    answers=read(DATA/'key.json')['answers']
    y=np.array([answers[k]['depth_m'] for k in ids],float)
    areas=np.array([answers[k]['survey_area'].strip() for k in ids])
    draws=shuffles(groups,areas)
    result={}
    with np.errstate(over='raise',divide='raise',invalid='raise'):
        for variant in METHODS:
            result[variant]=calculate(variant,y,groups,areas,draws,layout)
            scores=result[variant]['rank_tests']
            print(variant,[v['center']['partial'] for v in scores.values()])
    for k in ['nearest_medians','references']:
        verify(result['original'][k]==result['finer'].pop(k),'same position check')
    report=dict(source='https://github.com/kravtsovd/giza-radar-check/issues/2',
                checks='WGS84 inverse by Vincenty. Rank residuals by successive subtraction of orthogonal vectors. Permutations reconstructed separately. No fit to radar depth.',
                identifiers=ids,results=result)
    return report


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,help='Optional local report. Does not replace an existing file.')
    arg=ap.parse_args()
    doc=main()
    if arg.out:
        with arg.out.open('x') as f:f.write(json.dumps(doc,allow_nan=False,separators=(',',':'))+'\n')
        print(digest(arg.out))

