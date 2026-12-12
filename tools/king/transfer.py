"""Fixed-setting study across rooms. See transfer_plan.json. Use the separate trial for blind depths."""
# the input crop affects fractional shifts, even at identical coordinates.
import argparse, json, sys
from pathlib import Path
from datetime import datetime, timezone
import king_recheck as old
from king_recheck import np, fft

HERE = Path(__file__).resolve().parent
PLAN = old.read(HERE/'transfer_plan.json')
ALTERNATE = {row[0]:row[1:] for row in PLAN['other_origins_lat_lon_hae']}
DEFAULT = 'Khufu'
GRID = np.r_[np.arange(-75.,0.,.5),np.arange(.5,75.01,.5)]
RANK = {'20240916':31,'20241004':32,'20250602':31}
GUARD = 80

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.new')
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=1,default=lambda x:x.tolist())+'\n')
    tmp.replace(path)

def geographic(geo, site, en):
    if site==DEFAULT:
        return geo.geographic(en, geo.PAVEMENT)
    lat,lon,alt=ALTERNATE[site]
    a=np.deg2rad(lat)
    w=1-.0066943799901413165*np.sin(a)**2
    north=np.pi/180*6378137*(1-.0066943799901413165)/w**1.5
    east=np.pi/180*6378137*np.cos(a)/np.sqrt(w)
    return np.column_stack([lat+en[:,1]/north,lon+en[:,0]/east,np.full(len(en),alt)])

def layout(geo,site,group):
    steps=np.vstack(([0.,0.],geo.ring((8,16,24,32),8)))
    refs=geo.ring((48,),32)
    orig=np.vstack([*[steps+[e,n] for e,n,_ in geo.SITES.values()],refs])
    names={k:v for cat in group for k,v in PLAN[cat].items()
           if (site==DEFAULT and k not in ALTERNATE) or k==site}
    if 'King' in names:
        names['King']=[*geo.SITES['King'][:2],43.]
    en=np.vstack([*[steps+value[:2] for value in names.values()],refs])
    assert len(en)==33*len(names)+32
    return names,en,geographic(geo,site,en),geographic(geo,site,orig)

def boundaries(scene,ice,pts,template):
    rc=scene.rpc(pts)
    base=scene.rpc(template)
    guard=np.array([148,660] if ice else [660,148])
    lo=np.floor(base.min(axis=0)).astype(int)-guard
    hi=np.ceil(base.max(axis=0)).astype(int)+guard
    shape=tuple(fft.next_fast_len(int(x)) for x in hi-lo)
    center=np.floor(rc).astype(int)+1-lo
    margin=np.minimum(center,np.asarray(shape)-center)
    return rc,center,lo,shape,margin

def assemble(measure,scene,ice,pts,template):
    rc,centers,origin,shape,margin=boundaries(scene,ice,pts,template)
    assert margin.min()>=GUARD
    _,spacing,_,_,look,_=measure.model_inputs(scene,ice,template)
    image=scene.read(origin,shape)
    if ice:
        centers=centers[:,::-1]
        image=np.ascontiguousarray(image.T)
    def patch(az,rg):
        return (centers[:,0,None,None]+np.arange(-az,az)[None,:,None],
                centers[:,1,None,None]+np.arange(-rg,rg)[None,None,:])
    fine=patch(12,16)
    power=np.median(abs(image[fine])**2,axis=(1,2))
    return rc,spacing,patch(64,64),fine,look,power

def run_site(measure,scene,day,site,archive,folder,geometry):
    ice=day=='20250602'
    main=['sentinel','primary','controls'] if site==DEFAULT else ['controls']
    all_rows=main+(['secondary'] if site==DEFAULT else [])
    names,en,pts,template=layout(measure.geo,site,all_rows)
    runs=[(names,en,pts,template,'original')]
    if boundaries(scene,ice,pts,template)[-1].min()<GUARD:
        assert site==DEFAULT
        n2,e2,p2,t2=layout(measure.geo,site,['secondary'])
        runs=[(*layout(measure.geo,site,main),'original'),(n2,e2,p2,np.vstack((t2,p2)),'larger')]
    result={}
    for names,en,pts,temp,kind in runs:
        rc,centers,lo,shape,margin=boundaries(scene,ice,pts,temp)
        if margin.min()<GUARD:raise ValueError('Insufficient crop margin')
        print(day,site,kind,len(names),len(en),'margin',margin.min(),'shape',shape,flush=True)
        if geometry:continue
        model=assemble(measure,scene,ice,pts,temp)
        time,track,power,quality=old.native_measure(measure,model,
            np.linspace(.25,.75,193)*scene.T,(slice(None),))
        k=measure.core.steering(scene,time,pts)/.48
        packet=dict(time=time,track=track,k=k,power=power,rc=rc,enu0=en,points=pts,
                    names=np.array(list(names)),height=np.array([v[2] for v in names.values()]))
        path=folder/(day+'_'+site+'_'+kind+'.npz')
        tmp=path.with_suffix('.partial')
        with tmp.open('wb') as f:np.savez_compressed(f,**packet)
        tmp.replace(path)
        entry=dict(file=path.name,sha256=old.digest(path),names=list(names),margin_px=margin.min(),
            native_origin=lo,native_shape=shape,quality=quality)
        if 'King' in names:
            with np.load(archive,allow_pickle=False) as ar:
                assert np.max(np.abs(temp-ar['lat_lon_hae']))<1e-9
                c=np.r_[0:33,len(temp)-32:len(temp)]
                saved=old.complex_shift(ar['adjacent_shift'],ar['spacing'])[:,c]
            delta=np.max(np.abs(track[:,np.r_[0:33,len(en)-32:len(en)]]-saved))
            entry['king_track_max_delta_m']=delta
            if delta>1.e-6:raise ValueError('King track failed replay')
        result[site+'_'+kind]=entry
    return result

def remeasure(folder,root,replay,manifest,geometry):
    for f,sha in manifest['evidence_sha256'].items():old.verify(replay/f,sha)
    sys.path.insert(0,str(replay.resolve()))
    import measure
    for day,v in manifest['dates'].items():
        result={}
        archive=replay/(day+'.npz')
        old.verify(archive,v['npz_sha256'])
        image,=[root/r['relative_path'] for r in v['slc_files'] if r['relative_path'].endswith('.tif')]
        if not geometry:
            for row in v['slc_files']:old.verify(root/row['relative_path'],row['sha256'])
        scene=measure.ice.Iceye(image.parent) if day=='20250602' else measure.core.Scene(image)
        try:
            for site in [DEFAULT,*ALTERNATE]:
                result.update(run_site(measure,scene,day,site,archive,folder,geometry))
                if not geometry:save(folder/(day+'_receipt.json'),result)
        finally:scene.f.close()

def profiles(y,k,chol,heights):
    # Compare every trial height at each point, with the same nuisance fit and whitening as the archived analysis.
    return np.vstack([old.score(y[:,j:j+1],np.exp(1j*k[:,j,None]*heights),chol)
                      for j in range(y.shape[1])])

def score_packet(z):
    track=z['track']
    k=z['k']
    refs=track[:,-32:]
    obs,resid=old.reference_residual(track[:,:-32],refs)
    chol=old.factor(resid,.25)
    names=list(z['names'].astype(str))
    results={}
    for n,(key,h) in enumerate(zip(names,z['height'])):
        sl=slice(n*33,n*33+33)
        y=obs[:,sl]
        ks=k[:,sl]
        atom=np.exp(1j*ks*h)
        point=old.rank_set(track[:,sl],atom,z['power'][sl],refs)
        perf=profiles(y,ks,chol,GRID)
        ranks=(perf[0:1]>perf[1:]).sum(axis=0)
        ok=(ranks>=31)&(ranks>max(point['rms']['beaten'],point['power']['beaten']))
        inject=profiles(atom[:,:1],ks[:,:1],chol,GRID)[0]
        rival=np.array([PLAN['primary']['Gallery'][2],43,56.6,PLAN['primary']['Void'][2]])
        exact=profiles(y[:,:1],ks[:,:1],chol,np.r_[rival,h])[0]
        np.testing.assert_allclose(exact[-1],point['focus']['target'],rtol=2e-8,atol=1e-13)
        j=int(np.argmax(perf[0]))
        phase_step=np.abs(np.diff(ks[:,0]*h)).max()
        recovered=GRID[inject.argmax()]
        results[str(key)]=dict(height=h,gate=point['gate'],focus=point['focus']['target'],
              ranks=[point[f]['beaten'] for f in ('focus','power','rms')],
              best_peer=point['focus']['best_neighbor'],median_peer=point['focus']['median_neighbor'],
              peak=GRID[j],peak_score=perf[0,j],within_3m=abs(GRID[j]-h)<=3,
              n_better_labels=int((perf[0]>exact[-1]+1e-12).sum()),
              n_grid_pass=int(ok.sum()),grid_pass=GRID[ok],injected_max=recovered,phase_step_rad=phase_step,
              sampling_check=(abs(recovered-h)<=.5 and phase_step<np.pi),
              match_Gallery_King_Stack_Void=exact[:4],fixed_offsets=point['focus']['positions'],
              at=old.distances(z['enu0'][sl],z['enu0'][-32:]),focus_profile=perf[0],rank_profile=ranks)
    overlap=[]
    for u,v in (('King','Stack'),('Gallery','Void')):
        if u not in names or v not in names:continue
        i,j=names.index(u)*33,names.index(v)*33
        d=np.abs(np.floor(z['rc'][i])-np.floor(z['rc'][j]))
        if z['file_is_ice']:d=d[::-1]
        overlap.append(dict(pair=[u,v],distance_m=np.linalg.norm(z['enu0'][i]-z['enu0'][j]),delta_az_rg_px=d,
              coarse_fraction=np.prod(np.maximum(0,1-d/128)),
              fine_fraction=np.prod(np.maximum(0,1-d/np.array([24,32]))),
              track_corr_abs=abs(np.vdot(old.centered(obs[:,i]),old.centered(obs[:,j])))/
                   np.linalg.norm(old.centered(obs[:,i]))/np.linalg.norm(old.centered(obs[:,j]))))
    return results,overlap

def judge(folder,manifest):
    days={}
    full_profiles={}
    for day in manifest['dates']:
        checks=old.read(folder/(day+'_receipt.json'))
        rows={}
        overlaps=[]
        full_profiles[day]={}
        for entry in checks.values():
            p=folder/entry['file']
            old.verify(p,entry['sha256'])
            with np.load(p,allow_pickle=False) as src:
                res,c=score_packet({**src,'file_is_ice':day=='20250602'})
            assert len(rows.keys() & res.keys())==0
            overlaps.extend(c)
            for k,v in res.items():
                full_profiles[day][k]={j:v.pop(j) for j in ('fixed_offsets','focus_profile','rank_profile')}
            rows.update(res)
        if not rows['King']['ranks'][0]==RANK[day]:
            raise ValueError('King score failed replay')
        assert set(rows)==set().union(*(PLAN[g] for g in ('sentinel','primary','controls','secondary')))
        days[day]=dict(rows=rows,overlap=overlaps)
    t,u=[days[d]['rows'] for d in PLAN['transfer_dates']]
    both={k:dict(location=t[k]['gate'] and u[k]['gate'],height=t[k]['within_3m'] and u[k]['within_3m'],
        sampling=t[k]['sampling_check'] and u[k]['sampling_check'],
        signed_heights_passing_both=np.intersect1d(t[k]['grid_pass'],u[k]['grid_pass'])) for k in t}
    support=[k for k in PLAN['primary'] if both[k]['location']]
    metric=[k for k in support if both[k]['height'] and both[k]['sampling']]
    controls=[k for k in PLAN['controls'] if both[k]['location']]
    transfer=len(support)>=2 and not controls
    out=dict(plan_sha256=old.digest(HERE/'transfer_plan.json'),code_sha256=old.digest(Path(__file__)),
             guard_king=[days[d]['rows']['King']['ranks'][0] for d in RANK],transfer=transfer,
             transfer_without_stack=transfer and 'Gallery' in support and 'Void' in support,
             metric=transfer and len(metric)>=2,locations=support,heights=metric,control_pass=controls,
             ranks='strict wins against 32 peers in order of focus, power, RMS',both=both,days=days)
    save(folder/'transfer_profiles.json',dict(grid=GRID,days=full_profiles))
    save(folder/'transfer_result.json',out)
    print('Transfer:',support,'metric:',metric,'controls:',controls)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--folder',type=Path,required=True)
    ap.add_argument('--root',type=Path)
    ap.add_argument('--replay',type=Path,default=HERE.parent/'replay')
    ap.add_argument('--mode',choices=['geometry','measure','judge','all'],default='all')
    a=ap.parse_args()
    manifest=old.frozen_manifest()
    if a.mode in ('geometry','measure','all'):
        if not a.root:ap.error('--root is required')
        remeasure(a.folder,a.root,a.replay,manifest,a.mode=='geometry')
    if a.mode in ('judge','all'):judge(a.folder,manifest)

