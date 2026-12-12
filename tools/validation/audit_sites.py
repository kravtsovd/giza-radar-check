"""Audit Trial 2 without access to any answer file.

The forecast remains the one from sites.py. This program never alters a score.
Its inputs and commitments are at https://github.com/kravtsovd/giza-radar-check/issues/2.
"""
from __future__ import annotations
from collections import Counter
from itertools import combinations_with_replacement
from pathlib import Path
import json
import hashlib
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import sites as s
import judge
from evaluate import load, digest, locked, require
import locate as loc

EXPECTED = {
    'sites.py': 'b4e46b7b3b6aa8c7e1934963bb4e9ed88c75246a38f11020dd9ba5f34378cbaf',
    'judge.py': 'b3a8f53ab7900a1247eea39d759ebe4e4d87c069b5327a26fa37fea59be34dbe',
    'protocol.json': '94e14cb3a86a4d8269e1a3865d8263590ec8ce2b7fdf15faa590bcea05f2faef'}
EXPECTED_FIELD = {'targets.json': '45cf00c5c66c6505013c46c62c6ecb1375c3ccc7fcb8e96f682e6b278579574f', 'key.json': 'ea79fb733b39e9632fd90cab4552ffefc762edf351a5042be09a14dac7a4d988'}
WRAPPER = 'd6c1165c00ef1bdb3c62cd5bd8e24fa44d2f81b4d45e7f950b202ac522320d68'
TRIAL_ONE = 'e21249d590b802f46d206ad484d64ce73831302fcc6753aba3e9f61593f71ab6'
RUNS = ('center', 'north', 'south')
DATES = ('20240916', '20241004', '20250602')
CASES = ('primary','P10','open','no_flanks','layer','permuted_time','injected','disk_mean','disk_max')


def layout(args):
    # never read labels to declare a duplicate or a nearby pair.
    for name, h in EXPECTED.items():
        require(digest(Path(__file__).parent / name) == h, 'Study code differs from the public record')
    require(s.field() == EXPECTED_FIELD and digest(args.targets) == EXPECTED_FIELD['targets.json'], 'Wrong coordinate file')
    require(s.code_id() == judge.code() == WRAPPER, 'Wrapper fingerprint')
    require(digest(args.trial_one_targets) == TRIAL_ONE, 'Trial 1 geography changed')
    a = load(args.work / 'locations.json')
    rows, old = loc.inputs(args.targets), loc.inputs(args.trial_one_targets)
    require(a['code'] == WRAPPER and a['field'] == EXPECTED_FIELD and a['plan'] == judge.DESIGN, 'Geography receipt')
    ids = [r['id'] for r in rows]
    groups = [r['building_group'] for r in rows]
    n = len(rows)
    require(n == 80 and len(set(groups)) == 53 and len(old) == 30, 'Population sizes')
    require(ids == a['ids'] and list(RUNS) == a['sites'], 'Ordering')
    coords = np.asarray(a['terrain_lat_lon_hae']).reshape(3,n,3)
    np.testing.assert_array_equal(coords[0,:,:2], [[r['lat'],r['lon']] for r in rows])
    _,_,d = loc.GEOD.inv(coords[0,:,1].repeat(2), coords[0,:,0].repeat(2),
                        coords[1:,:,1].T.flatten(), coords[1:,:,0].T.flatten())
    require(np.max(np.abs(d-40)) < 1e-6, 'Offset control distances')
    require((coords[1,:,0] > coords[0,:,0]).all() and (coords[2,:,0] < coords[0,:,0]).all(), 'Offsets reversed')
    require(np.max(abs(coords[1:,:,1]-coords[0,:,1])) < 1.e-9, 'Decoy longitude')
    h, parts = loc.surface(args.heights, [dict(lat=x[0],lon=x[1]) for x in coords.reshape(-1,3)])
    np.testing.assert_array_equal(h,coords.reshape(-1,3))
    np.testing.assert_array_equal(parts,a['dsm_geoid'])
    old_coords,_ = loc.surface(args.heights,old)
    all_coords = np.vstack([h,old_coords])
    xyz = loc.footprint(all_coords)
    np.testing.assert_allclose(xyz[7::35],all_coords,atol=1.e-9,rtol=0.)
    shifts = xyz[:n*105].astype('<f8')
    positions = hashlib.sha256(shifts.tobytes()).hexdigest()
    error = [r['horizontal_uncertainty_m'] for r in rows]
    arms = dict(zip((*RUNS,'trial1'),[np.arange(n)+n*j for j in range(3)]+[np.arange(len(old))+3*n]))
    groups = np.array(['2_'+v for v in groups]*3+['1_'+r['building_group'] for r in old])
    rad = np.array(error*3+[r['horizontal_uncertainty_m'] for r in old])
    profile = dict(public_record='https://github.com/kravtsovd/giza-radar-check/issues/2', signed_code=WRAPPER,
                   coordinate_digest=digest(args.targets), first_trial_digest=TRIAL_ONE, field_code=EXPECTED_FIELD,
                   positions=positions, new=n, old=len(old), building_size_counts=dict(sorted(Counter(Counter(groups[:n]).values()).items())),
                   radius_m_counts=dict(sorted(Counter(error).items())), largest_offset_error_m=float(np.max(np.abs(d-40))),
                   notes=['No field answers enter these calculations.', 'The coordinate radius is a horizontal uncertainty, not a change to the signed decision.',
                          'Support counts use nominal rectangular chips before tracking. Filtering in azimuth can mix distant pixels sharing range columns.',
                          'Touching supports can share input. Disjoint rectangles alone do not show statistical independence.',
                          'A component is a connected set of openings under the given footprint rule. No effective sample size is inferred.'])
    return rows,groups,all_coords,rad,arms,xyz,profile


def pair_index(arms):
    for a,b in combinations_with_replacement(arms,2):
        if a == b == 'trial1':
            continue
        ia, ib = arms[a], arms[b]
        if a == b:
            i,j = np.triu_indices(len(ia),1)
        else:
            i,j = np.indices((len(ia),len(ib))).reshape(2,-1)
        yield a+'_'+b,ia[i],ib[j],ia,ib


def distance_summary(arms,coords,groups,rad):
    out = {}
    for name,i,j,ia,ib in pair_index(arms):
        _,_,d = loc.GEOD.inv(coords[i,1],coords[i,0],coords[j,1],coords[j,0])
        overlap = d <= rad[i]+rad[j]
        out[name] = dict(pairs=len(d),minimum_m=float(min(d)),within_1_m=int(sum(d<1)),within_5_m=int(sum(d<5)),
                         intersect_uncertainty=int(np.sum(overlap)),intersect_other_building=int(np.sum(overlap&(groups[i]!=groups[j]))),
                         exact_duplicates=int(sum(d<1.e-5)))
    return out


def components(A):
    total,labels = connected_components(csr_matrix(A), directed=False)
    return dict(connected_sets=int(total), largest_set=int(max(np.bincount(labels))))


def footprint_counts(px,arms,groups):
    out = {}
    for name,i,j,ia,ib in pair_index(arms):
        # The 35 by 35 point comparison is chunked to bound memory on a laptop.
        left,right=name.split('_')
        same = groups[i]==groups[j]
        flags = {}
        for lo in range(0,len(i),96):
            sl=slice(lo,lo+96)
            ax,rg = np.abs(px[i[sl],:,None]-px[j[sl],None,:]).transpose(3,0,1,2)
            for label, test in [('pixel',(ax==0)&(rg==0)), ('fine',(ax<24)&(rg<32)), ('coarse',(ax<128)&(rg<128)), ('shared_range',rg<128)]:
                for region, hit in [('center',test[:,7,7]),('middle_five',test[:,5:10,5:10].any((1,2))),('all_35',test.any((1,2)))]:
                    k=label+'_'+region
                    if k not in flags:flags[k]=np.zeros(len(i),bool)
                    flags[k][sl]=hit
        cur=out[name]=dict(pairs=len(i),same_group=int(same.sum()),rules={})
        for k,f in flags.items():
            q=cur['rules'][k]=dict(any=int(f.sum()),same_group=int(np.sum(f&same)),different_group=int(np.sum(f&~same)))
            if left==right:
                mat=np.zeros((len(ia),len(ia)),bool)
                mat[i[f]-ia[0],j[f]-ia[0]]=True
                q.update(components(mat))
                q['sites_with_shared_inputs']=int(sum((mat|mat.T).any(axis=0)))
            else:
                q['left_sites_with_overlap']=len(set(i[f]))
                if right!='trial1':q['paired']=int(np.sum(f&((i-ia[0])==(j-ib[0]))))
        for tag in ('pixel','fine','coarse','shared_range'):
            c,m,a=(cur['rules'][tag+'_'+t]['any'] for t in ('center','middle_five','all_35'))
            require(c<=m<=a, 'Nested stencil counts')
    return out

def scenes(args,rows,groups,arms,xyz,q):
    n=len(rows)
    require(tuple(loc.DATES)==DATES and tuple(s.predict.CASES)==CASES,'Scene order or cases')
    history=q['scenes']={}
    readouts={}
    for date in DATES:
        with loc.scene(args.root,date,verify=False) as sc:
            geom=loc.mapping(sc,xyz)
            p=geom['pts']
            points=p[:105*n]
            unq=np.unique(points,axis=0)
            ring=footprint_counts(p.reshape(-1,35,2),arms,groups)
            ctr=s.site_pair_counts(points,n)
            for name, data in ctr.items():
                for k in ('coarse','fine'):
                    a=ring[name]['rules'][k+'_center']
                    require(data[k]==a['any'],'Support disagreement')
                    if k+'_corresponding' in data:require(data[k+'_corresponding']==a['paired'],'Pairs')
            info=loc.quality(sc,xyz[:n*35],{k:(v[:n*35] if k in ('native','pts','scale_per_m') else v) for k,v in geom.items()})
            h=[float(t) for t in info['ground_error_for_3m_height_min_med_max']]
            rec=history[date]=dict(geometry=ring,unique=len(unq),total=len(points),horizontal_m_for_3_m_vertical_error=h,
                                   dt=float(info['dt']),prf=float(info['prf']),alias_period_m_median=float(info['alias_period_m_median']),
                                   one_cycle_at_W_median=float(info['one_cycle_at_W_median']))
            tag=s.fingerprint(WRAPPER,digest(args.targets),date,q['positions'])
            rec['signature']=tag
            cache=args.work/date/'fourier.json'
            if cache.exists():require(load(cache)['batch']==tag,'Cached coordinates changed')
            print(date,len(unq),[ring['center_center']['rules'][k]['any'] for k in ('pixel_all_35','fine_all_35','coarse_all_35')], flush=True)
            if args.full:
                readouts[date]=review_look(args.work,date,tag,points,rows,ctr)
    return readouts


def review_look(w,date,tag,pts,rows,ctr):
    report=load(w/date/'audit.json')
    require(report['signature']==tag and report['date']==date and report['files_verified'],'Scene receipt')
    require(report['grid_checks'] and report['grid_disagreements']==0 and report['center_overlaps']==ctr,'Bad grid')
    require(report['measurements']==len(pts) and report['unique_pixels']==len(np.unique(pts,axis=0)),'Grid size')
    n=len(rows)
    h=locked(w,date+'.sha256')
    with np.load(w/(date+'.npz'),allow_pickle=False) as d:
        require(str(d['signature'])==tag and d['ids'].tolist()==[a['id'] for a in rows],'Measurement ordering')
        np.testing.assert_array_equal(pts,d['points'])
        raw=d['raw']
        require(raw.shape==(3,n,35,1701,5) and np.isfinite(raw).all(),'Dimensions')
        del raw
    locked(w,date+'_profiles.sha256')
    out={}
    with np.load(w/(date+'_profiles.npz'),allow_pickle=False) as d:
        require(str(d['signature'])==s.fingerprint(tag,h,WRAPPER),'Profile receipt')
        for site in RUNS:
            out[site]={}
            for mode in CASES:
                a=d[site+'_'+mode]
                require(a.shape==(n,200) and (a>=0).all() and np.isfinite(a).all(),'Invalid depth score')
                v=a.max(axis=-1)
                a[v>0]/=v[v>0,None]
                out[site][mode]=a
    return out


def verify(args,readouts,rows):
    w=args.work
    seal=locked(w,'forecast.sha256')
    doc=load(w/'forecast.json')
    require(doc['protocol']==judge.DESIGN and doc['code']==WRAPPER and doc['implementation']==judge.METHOD,'Study mismatch')
    require(doc['dates']==list(DATES) and doc['field']==EXPECTED_FIELD and doc['model']=='open','Source record')
    require(doc['measurement_audits']=={d:digest(w/d/'audit.json') for d in DATES},'Measurement record')
    require(set(doc['records'])==set(RUNS),'Missing site')
    g=[r['building_group'] for r in rows]
    z=np.arange(1,201,dtype=float)/4
    checked=0
    for site in RUNS:
        predicted=doc['records'][site]
        require([r['id'] for r in predicted]==[a['id'] for a in rows],'Forecast ordering')
        for n,row in enumerate(predicted):
            require(row['injected_m']==[5.25,12.25,19.25,28.25][n%4],'Changed control')
            modes={}
            for mode in CASES:
                v=np.array([readouts[d][site][mode][n] for d in DATES])
                modes[mode]=np.sort(v,axis=0)[1]
            residual=[]
            for date in DATES:
                a=readouts[date][site]['primary']
                modes[date]=a[n]
                bank=np.sort(a[np.asarray(g)!=g[n]],axis=0)
                m=len(bank)
                residual.append(a[n]-.5*(bank[(m-1)//2]+bank[m//2]))
            modes['without_shared_profile']=np.maximum(0,np.sort(residual,axis=0)[1])
            require(set(row['predicted_m'])==set(modes),'Forecast family mismatch')
            for mode,v in modes.items():
                best=z[v==v.max()]
                val=float(best[(len(best)-1)//2]) if v.max()>0 else None
                require(val==row['predicted_m'][mode],'Forecast mismatch at '+mode)
                checked+=1
    require(checked==3*80*13,'Coverage')
    return dict(forecast=seal,checked=checked,locations=len(RUNS),targets=len(g),variants=13,
                tests_per_date=[load(w/d/'audit.json')['grid_checks'] for d in DATES])


def main():
    p=loc.parser()
    p.add_argument('--trial-one-targets',type=Path,required=True)
    p.add_argument('--full',action='store_true')
    args=p.parse_args()
    rows,groups,coords,rad,arms,xyz,q=layout(args)
    q['distances']=distance_summary(arms,coords,groups,rad)
    x=scenes(args,rows,groups,arms,xyz,q)
    q['checker']=digest(Path(__file__))
    target='roster_audit.json'
    if args.full:
        q['forecast_audit']=verify(args,x,rows)
        print('Verified',q['forecast_audit'])
        target='forecast_audit.json'
    s.fixed_json(args.work/target,q)


if __name__=='__main__':
    main()

