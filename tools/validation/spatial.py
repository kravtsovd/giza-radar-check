"""Geographic checks for the withheld second sample, fixed before unsealing.

See spatial_plan.json and precision_plan.json. Only the output of judge.py
(or judge_precision.py) supplies depths. Geometry can run without predictions.
No estimate is fitted to the survey or fed back into the decision.
"""
from pathlib import Path
import argparse
import hashlib
import math
from collections import Counter
import numpy as np
from scipy.stats import rankdata
import sites
import judge
from sites import GEOD, require, locked, load, digest, ROOT, fixed_json
from evaluate import group_rows, median_other

PLAN=locked(ROOT,'spatial_plan.sha256')
N=2048
RADIUS=16.
METHODS=['center','north','south','median_other','nearest_five','nearest_five_beyond_16m']


def distances(a,b):
    m,n=len(a),len(b)
    left,right=np.repeat(a,n,axis=0),np.tile(b,(m,1))
    return np.asarray(GEOD.inv(left[:,1],left[:,0],right[:,1],right[:,0])[2]).reshape(m,n)


def sets_by_distance(mat,groups):
    d=mat[0]
    same=(groups[:,None]==groups)
    clean_all=((d>RADIUS)|np.eye(len(d),dtype=bool)).all(axis=1)
    clean_other=((d>RADIUS)|same).all(axis=1)
    clean_controls=(mat[1:]>RADIUS).all(axis=(0,2))
    masks=dict(all=np.ones(len(d),bool),alone=clean_all,near_any=~clean_all,
               only_own_building=clean_other,near_other_building=~clean_other,
               both_controls_clear=clean_controls)
    return {key:np.flatnonzero(mask) for key,mask in masks.items()}


def thin(orders,distance,groups,min_m):
    # the retained sets use coordinates only, so each forecast gets the same members.
    conflict=(distance<=min_m)|(groups[:,None]==groups)
    masks=np.zeros(orders.shape,dtype=bool)
    for j,order in enumerate(orders):
        bad=np.zeros(len(groups),bool)
        for k in order:
            if not bad[k]:
                masks[j,k]=True
                bad|=conflict[k]
        require(bad.all() and masks[j,order[0]],'Non-maximal or out of order')
    # Independent checks on every retained set, including borderline distance and shared buildings.
    for mask in masks:
        sub=np.flatnonzero(mask)
        require(len(sub)==len(set(groups[sub])),'Duplicate building')
        require(int(conflict[np.ix_(sub,sub)].sum())==len(sub),'Overlapping locations')
        require(conflict[sub].any(axis=0).all(),'Lost location')
    return masks


def quantiles(x):
    x=np.asarray([v for v in x if v is not None],float)
    if not len(x):return None
    require(np.isfinite(x).all(),'Nonfinite diagnostic')
    return dict(defined=len(x),values_10_50_90=np.percentile(x,[10,50,90]).tolist(),
                positive=int((x>1.e-12).sum()),negative=int((x < -1.e-12).sum()),
                zero=int((np.abs(x)<=1.e-12).sum()))


def geometry(args):
    spec=load(ROOT/'spatial_plan.json')
    loc=load(args.work/'locations.json')
    require(spec['main_sha256']==judge.DESIGN==loc['plan'],'Changed protocol')
    require(spec['targets_sha256']==digest(args.targets)==loc['field']['targets.json'],'Changed roster')
    rows=sites.roster(args.targets)
    ids=[r['id'] for r in rows]
    groups=np.array([r['building_group'] for r in rows])
    n=len(ids)
    require(ids==sorted(loc['ids'])==loc['ids'] and len(set(ids))==n==80,'Ordering')
    require(all(t['horizontal_uncertainty_m']==8. for t in rows),'Uncertainty')
    require(loc['sites']==list(sites.SITES) and len(set(groups))==53,'Sites')
    xyz=np.asarray(loc['terrain_lat_lon_hae']).reshape(3,n,3)
    raw=np.array([[[r['lat'],r['lon']] for r in block] for block in sites.moves(rows)])
    np.testing.assert_array_equal(xyz[:,:,:2],raw)
    h=np.asarray(loc['dsm_geoid']).reshape(3,n,2)
    np.testing.assert_array_equal(h.sum(axis=2),xyz[:,:,2])
    D=np.stack([distances(g,raw[0]) for g in raw])
    np.testing.assert_allclose(np.diagonal(D,axis1=1,axis2=2),np.repeat([[0.],[40.],[40.]],n,axis=1),atol=1.e-6)
    np.testing.assert_allclose(D[0],D[0].T,atol=1.e-6)
    members=sets_by_distance(D,groups)
    rg=np.random.default_rng(12122026)
    orders=np.asarray([rg.permutation(n) for i in range(N)])
    panels={str(gate):thin(orders,D[0],groups,gate) for gate in [16,32]}
    # WGS84 inverse on a local tangent plane at the mean center. Compare all forecasts to the same survey trend.
    c=raw[0]
    az,_,length=GEOD.inv(np.full(n,np.mean(c[:,1])),np.full(n,np.mean(c[:,0])),c[:,1],c[:,0])
    x=length*np.sin(np.radians(az))
    y=length*np.cos(np.radians(az))
    variables=np.column_stack([x,y,h[0,:,0]])
    summary=dict(plan=PLAN,targets=digest(args.targets),locations=n,buildings=len(set(groups)),
                 radius_m=RADIUS,subsets={k:dict(n=len(v),buildings=len(set(groups[v]))) for k,v in members.items()},
                 orders_hash=hashlib.sha256(orders.astype('<i4').tobytes()).hexdigest(),
                 thinned={k:dict(hash=hashlib.sha256(v.tobytes()).hexdigest(),number=N,
                                  distinct=len(np.unique(v,axis=0)),sizes=quantiles(v.sum(axis=1))) for k,v in panels.items()},
                 conventions=['One list of permutations for both separation limits and both forecasts.',
                              'Height is the Copernicus surface model without the geoid correction.',
                              'Use one observation per building in each thinned set. No area or radar adjustment in thinning.',
                              'Shifts are predictions of the same labels. Use the central coordinates to detrend each.',
                              'Panel count is not an independent sample size or a confidence level.'])
    return ids,groups,D[0],members,panels,variables,summary


def nearby(depth,g,d,minimum):
    blocks=group_rows(g)
    med=np.array([np.median(depth[ix]) for ix in blocks])
    result=np.empty(len(g))
    for i,building in enumerate(g):
        pairs=sorted((float(d[i,ix].min()),g[ix[0]],j) for j,ix in enumerate(blocks)
                     if g[ix[0]]!=building and d[i,ix].min()>minimum)
        require(len(pairs)>=5,'Too few nearby buildings')
        result[i]=np.median(med[[p[2] for p in pairs[:5]]])
    return result


def assemble(args,ids,g,d):
    h=locked(args.work,'forecast.sha256')
    require(h==args.forecast_sha256,'Public prediction digest needed')
    data=load(args.work/'score.json')
    require(digest(args.work/'score.json')==args.score_sha256 and data['forecast']==h,'Score mismatch')
    require(data['protocol']==judge.DESIGN and data['field']==sites.field(), 'Study mismatch')
    rows=data['rows']
    require(ids==[r['id'] for r in rows] and g.tolist()==[r['group'] for r in rows], 'Survey order')
    area=np.array([r['area'] for r in rows])
    y=np.array([r['measured_m'] for r in rows])
    emitted=[[r['estimates_m'][name] for r in rows] for name in METHODS[:3]]
    x=np.asarray([[25 if v is None else v for v in z] for z in emitted])
    np.testing.assert_allclose(abs(x[0]-y),[r['evaluated_loss_m'] for r in rows],rtol=0,atol=1.e-12)
    np.testing.assert_allclose(abs(x[1:]-y).mean(axis=0),[r['mean_shifted_error_m'] for r in rows],rtol=0,atol=1.e-12)
    base=median_other(y,g)
    np.testing.assert_array_equal(base,[r['median_other_m'] for r in rows])
    x=np.vstack([x,base,nearby(y,g,d,0.),nearby(y,g,d,RADIUS)])
    hits=abs(x-y)<=3.
    hits[:3]&=np.asarray([[v is not None for v in z] for z in emitted])
    require(int(hits[0].sum())==data['center']['hits']['3'],'Wrong hit total')
    return y,area,x,hits,data


def corr_rank(x,y):
    if len(y)<=2:return [None]*len(x)
    u=rankdata(np.vstack([x,y]),axis=1)
    u-=u.mean(axis=1,keepdims=True)
    norm=np.linalg.norm(u,axis=1)
    return [float((u[j]@u[-1])/(v*norm[-1])) if v and norm[-1] else None for j,v in enumerate(norm[:-1])]


def report(y,g,x,hits,ix,single=False):
    if len(ix)==0:return dict(n=0)
    v=y[ix];a=x[:,ix]
    weight=np.full(len(ix),1/len(ix)) if single else judge.equal_weights(g[ix])
    err=abs(a-v)
    cost=err@weight
    raw=err.mean(axis=1)
    rates=hits[:,ix].mean(axis=1)
    rho=corr_rank(a,v)
    out=dict(n=len(ix),buildings=len(set(g[ix])),gain_over_shifts_m=float(.5*(cost[1]+cost[2])-cost[0]))
    out['gain_over_north_m']=float(cost[1]-cost[0])
    out['gain_over_south_m']=float(cost[2]-cost[0])
    out['gain_over_five_m']=float(cost[4]-cost[0])
    out['gain_over_distant_five_m']=float(cost[5]-cost[0])
    for i,name in enumerate(METHODS):
        out[name]=dict(mae_m=float(raw[i]),balanced_mae_m=float(cost[i]),hit_share=float(rates[i]),spearman=rho[i])
    return out


def panel(y,g,x,hits,masks):
    rows=[report(y,g,x,hits,np.flatnonzero(sub),True) for sub in masks]
    out={k:quantiles(r[k] for r in rows) for k in rows[0] if k.startswith('gain_')}
    for name in METHODS:
        out[name]={k:quantiles(r[name][k] for r in rows) for k in rows[0][name]}
    return out


def trend(y,g,x,areas,base):
    order=judge.permutations(g,areas)
    left=np.column_stack([areas==a for a in sorted(set(areas))]).astype(float)
    ranked=rankdata(y)
    variants=ranked[order]
    out=dict(permutations=len(order),distinct_depths=len(np.unique(y)),
             depth_multiplicities=dict(sorted(Counter(map(str,y)).items())),checks={})
    for i,label in [(2,'areas_and_plane'),(3,'areas_plane_and_surface')]:
        design=np.column_stack([left,base[:,:i]])
        project=np.eye(len(y))-design@np.linalg.pinv(design)
        np.testing.assert_allclose(project@design,0.,rtol=0,atol=1.e-8)
        np.testing.assert_allclose(project@project,project,rtol=0,atol=1.e-8)
        truth=np.vstack([ranked,variants])@project.T
        scale=np.linalg.norm(truth,axis=1)
        require(np.all(scale>1.e-10),'Rank trend absorbs field')
        forecast=rankdata(x[:3],axis=1)@project.T
        item=out['checks'][label]=dict(rank=int(np.linalg.matrix_rank(design)),scores={})
        for k,key in enumerate(METHODS[:3]):
            norm=np.linalg.norm(forecast[k])
            if norm<1.e-10:
                item['scores'][key]=None
                continue
            correlations=truth@forecast[k]/scale/norm
            obs=correlations[0]
            n=int((correlations[1:]>=obs-1.e-12).sum())
            item['scores'][key]=dict(partial_spearman=float(obs),equal_or_larger=n,
                                     directional_fraction=(1+n)/(1+len(order)))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--targets',type=Path,required=True)
    p.add_argument('--forecast-sha256')
    p.add_argument('--score-sha256')
    p.add_argument('--geometry-only',action='store_true')
    a=p.parse_args()
    ids,g,d,sub,panels,base,out=geometry(a)
    if a.geometry_only:
        print('Before scoring',fixed_json(a.work/'spatial_layout.json',out),out['subsets'],out['thinned'])
        return
    require(a.forecast_sha256 and a.score_sha256,'Use signed results')
    y,area,x,hits,source=assemble(a,ids,g,d)
    out.update(score=a.score_sha256,forecast=a.forecast_sha256,program=digest(Path(__file__)),
               isolated={k:report(y,g,x,hits,v) for k,v in sub.items()},
               thinnings={k:panel(y,g,x,hits,mask) for k,mask in panels.items()},
               residual_ranks=trend(y,g,x,area,base))
    original=out['isolated']['all']['center']
    require(abs(original['balanced_mae_m']-source['center']['group_balanced_mae_m'])<1e-10,'MAE')
    rho=source['center']['spearman']
    require(original['spearman']==rho or abs(original['spearman']-rho)<1e-10,'Rank')
    print('Geography',fixed_json(a.work/'spatial.json',out))


if __name__=='__main__':
    main()
