"""Same circle, slightly different samples. See azimuth_plan.json."""
# the original native window must remain identical for all 16 rotations.
from pathlib import Path
import argparse,sys
import numpy as np
from scipy import linalg
import references as ref
import transfer as tr
import king_recheck as core

HERE=Path(__file__).resolve().parent
SPEC=core.read(HERE/'azimuth_plan.json')
K=SPEC['phase_count']
R=SPEC['ref_per_phase']
N=33
M=K*R
assert K==16 and R==32 and M==512 and SPEC['step_deg']==360/M

def diag(x):
    med=np.median(x.real,axis=1)+1j*np.median(x.imag,axis=1)
    xx=core.centered(x-med[:,None])
    d=np.linalg.svd(xx,compute_uv=False)**2
    d=d/d.sum()
    return dict(n=len(x.T),common_rms_m=float(np.linalg.norm(med)/np.sqrt(len(med))),
       leading_power=d[:4],effective_modes=float(1/np.sum(d**2)),
       condition_after_shrinkage=float((.75*d[0]+.25/len(med))/(.75*max(0,d[-1] if x.shape[1]>=len(med) else 0.)+.25/len(med))))

def fit(z,sub,cov):
    atom=np.exp(1j*z['k']*SPEC['height_m'])
    y=z['track'][:,:N]
    obs,_=core.reference_residual(y,sub)
    _,q=core.reference_residual(y,cov)
    score=core.score(obs,atom,core.factor(q,.25))
    motion=np.mean(abs(obs)**2,axis=0)**.5
    power=z['power'][:N]
    n,v,r=[int(np.sum(a[0]>a[1:])) for a in (score,power,motion)]
    return dict(focus=n,power=v,rms=r,target=score[0],
                runner_up=float(np.sort(score[1:])[-2]),highest_neighbor=float(np.max(score[1:])),
                corrected_m=motion[0],gate=bool(n>=31 and n>max(v,r)))

def produce(args,manifest):
    for f,h in manifest['evidence_sha256'].items():core.verify(args.replay/f,h)
    sys.path.insert(0,str(args.replay.resolve()))
    import measure
    geo=measure.geo
    _,en0,pts0,template=tr.layout(geo,'Khufu',['sentinel'])
    en=np.vstack([en0[:N],geo.ring((SPEC['ring_m'],),M)])
    pts=geo.geographic(en,geo.PAVEMENT)
    picks=np.r_[0:N,N:len(pts):K]
    assert np.array_equal(en0,en[picks]) and np.array_equal(pts0,pts[picks])
    assert len(pts)==N+M
    for day,v in manifest['dates'].items():
        archive=args.replay/(day+'.npz')
        core.verify(archive,v['npz_sha256'])
        image,=[args.root/r['relative_path'] for r in v['slc_files'] if r['relative_path'].endswith('.tif')]
        ice=day=='20250602'
        if not args.geometry:
            for row in v['slc_files']:core.verify(args.root/row['relative_path'],row['sha256'])
        scene=measure.ice.Iceye(image.parent) if ice else measure.core.Scene(image)
        try:
            rc,centers,lo,shape,margin=tr.boundaries(scene,ice,pts,template)
            print(day,len(en),margin.min(),shape,flush=True)
            if margin.min()<tr.GUARD:raise ValueError('Native crop too small')
            if args.geometry:continue
            model=tr.assemble(measure,scene,ice,pts,template)
            time,track,power,qual=ref.track_all(measure,model,np.linspace(.25,.75,193)*scene.T)
            k=measure.core.steering(scene,time,pts[:N])/.48
            with np.load(archive,allow_pickle=False) as ar:
                c=np.r_[0:N,len(template)-R:len(template)]
                saved=core.complex_shift(ar['adjacent_shift'],ar['spacing'])[:,c]
                delta=float(np.max(abs(saved-track[:,picks])))
                dpos=float(np.max(abs(pts[picks]-ar['lat_lon_hae'][c])))
                assert delta<1.e-6 and dpos<1.e-9
                drc=float(np.max(abs(rc[picks]-scene.rpc(ar['lat_lon_hae'][c]))))
            path=args.folder/(day+'_azimuth.npz')
            with path.with_suffix('.tmp').open('wb') as f:
                np.savez_compressed(f,time=time,track=track,k=k,power=power,rc=rc,points=pts,en=en)
            path.with_suffix('.tmp').replace(path)
            receipt=dict(file=path.name,sha256=core.digest(path),native_shape=shape,origin=lo,margin_px=margin.min(),
                    original_max_track_delta_m=delta,original_max_rpc_delta_px=drc,original_max_coordinate_delta=dpos,
                    registration=qual,positions=len(en))
            tr.save(args.folder/(day+'_receipt.json'),receipt)
        finally:scene.f.close()

def one(z):
    ring=z['track'][:,N:]
    central=ring[:,::K]
    pixels=np.floor(z['rc'][N:]).astype(int)
    order=np.arange(0,M,K)
    cells=np.roll(pixels,-1,axis=0)-pixels
    d=dict(full_circle_unique_pixels=len(np.unique(pixels,axis=0)),
       consecutive_pixel_distance=np.percentile(np.linalg.norm(cells,axis=1),[0,25,50,75,100]),
       successive_ground_distance=float(2*SPEC['ring_m']*np.sin(np.pi/M)))
    cases={}
    for n in (32,64,128,256,512):
        for i in range(M//n):
            sub=ring[:,i::M//n]
            data=fit(z,sub,sub)
            data.update(spectrum=diag(sub),n=n,offset=i)
            cases[f'{n}/{i}']=data
            if n==R:
                data['mean_coarse_overlap_fraction']=float(np.mean(np.maximum(128-abs(pixels[order+i]-pixels[order]),0).prod(axis=1)/128**2))
                data['mean_fine_overlap_fraction']=float(np.mean(np.maximum(z['patch']-abs(pixels[order+i]-pixels[order]),0).prod(axis=1)/768))
                cases[f'median/{i}']=fit(z,sub,central)
                cases[f'covariance/{i}']=fit(z,central,sub)
    for j in range(R):
        sub=np.delete(central,j,axis=1)
        cases[f'omit/{j}']=dict(omitted_deg=360*j/R,**fit(z,sub,sub))
    return dict(geometry=d,rows=cases)

def judge(args,manifest):
    records={}
    for day in manifest['dates']:
        record=core.read(args.folder/(day+'_receipt.json'))
        path=args.folder/record['file']
        core.verify(path,record['sha256'])
        with np.load(path,allow_pickle=False) as file:
            z={k:file[k] for k in ('rc','en','k','power','track')}
            z['patch']=np.array([32,24] if day=='20250602' else [24,32])
            rec=one(z)
            for h in ('32/0','median/0','covariance/0'):
                assert rec['rows'][h]['focus']==tr.RANK[day] and rec['rows'][h]['gate']
            records[day]=dict(receipt=record,**rec)
    summary={}
    for name,count in [('32',16),('64',8),('128',4),('256',2),('512',1),('median',16),('covariance',16),('omit',32)]:
        def numbers(date,k):
            return [records[date]['rows'][f'{name}/{i}'][k] for i in range(count)]
        gates={date:numbers(date,'gate') for date in records}
        ranks={date:numbers(date,'focus') for date in records}
        passes=[i for i in range(count) if gates['20241004'][i] and gates['20250602'][i]]
        triple=[i for i in passes if gates['20240916'][i]]
        summary[name]=dict(count=count,date_passes={date:sum(gs) for date,gs in gates.items()},
               both_dates=passes,all_three=triple,focus_wins=ranks)
        print(name,'both',len(passes),'all',len(triple),'from',count,'by date',summary[name]['date_passes'])
    stable=len(summary['32']['both_dates'])>=8 and bool(summary['512']['both_dates'])
    out=dict(code_sha256=core.digest(Path(__file__)),plan_sha256=core.digest(HERE/'azimuth_plan.json'),
             stable=stable,summary=summary,dates=records,
             keys='For a number N, use the N uniformly spaced points at the listed starting phase. Median changes only the subtracted trace. Covariance changes only its noise matrix. Omit indexes a deleted reference. Starting angles in 0.703125 degree steps. Overlap is in native sample space, without assuming independence.')
    tr.save(args.folder/'azimuth_result.json',out)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path)
    cli.add_argument('--replay',type=Path,default=HERE.parent/'replay')
    cli.add_argument('--folder',type=Path,required=True)
    cli.add_argument('--geometry',action='store_true')
    cli.add_argument('--judge-only',action='store_true')
    args=cli.parse_args()
    for label in ('azimuth_lock.sha256','azimuth_plan.sha256','references_lock.sha256','transfer_lock.sha256'):
        for row in (HERE/label).read_text().splitlines():
            sha,f=row.split()
            core.verify(HERE/f,sha)
    manifest=core.frozen_manifest()
    if not args.judge_only:
        if not args.root:cli.error('Root of the three radar products is required')
        if not args.geometry:args.folder.mkdir(parents=True,exist_ok=True)
        produce(args,manifest)
    if not args.geometry:judge(args,manifest)
