"""Matched-distance controls for the King's Chamber. See references_plan.json.

Use the public replay input manifest in the adjacent king directory.
This test tracks the very same images as the original claim of transfer.
"""
# subtracting the same reference at two sites leaves different distances to the trace being removed.
from pathlib import Path
import sys, argparse
import numpy as np
import transfer as tr
import king_recheck as core
from scipy import fft

HERE=Path(__file__).resolve().parent
PLAN=core.read(HERE/'references_plan.json')
PICKS={k:v for section in ('primary','new_site','secondary') for k,v in PLAN[section].items()}
LABELS=('base','center_of_target','individual','base_subtract_local_cov','local_subtract_base_cov','raw')
SELECTION='20240916'
N=33
R=32

def footprints():
    groups={}
    for key,(e,n,h) in PICKS.items():
        groups.setdefault((e,n),{})[key]=h
    return groups

def geometry(measure,scene,ice):
    geo=measure.geo
    _,_,_,orig=tr.layout(geo,'Khufu',['sentinel'])
    steps=np.vstack(([0.,0.],geo.ring((8,16,24,32),8)))
    ring=geo.ring((48,),R)
    assert steps.shape==(N,2)
    for pos,names in footprints().items():
        loc=steps+pos
        en=np.vstack([loc,ring,(loc[:,None,:]+ring).reshape(-1,2)])
        pts=geo.geographic(en,geo.PAVEMENT)
        assert np.allclose(np.linalg.norm(en[N+R:].reshape(N,R,2)-loc[:,None,:],axis=2),48)
        margin=tr.boundaries(scene,ice,pts,orig)[-1]
        entries=[]
        if margin.min()<tr.GUARD:
            if margin[:N+R].min()>=tr.GUARD:
                entries.append(('old_base',orig,en[:N+R],pts[:N+R]))
            temp=np.vstack((orig,pts))
            entries.append(('expanded',temp,en,pts))
        else:
            entries.append(('original',orig,en,pts))
        for kind,temp,en,pts in entries:
            rc,centers,lo,shape,margin=tr.boundaries(scene,ice,pts,temp)
            assert margin.min()>=tr.GUARD
            yield names,kind,temp,en,pts,dict(origin=lo,shape=shape,guard=margin.min())

def track_all(measure,model,times):
    # Each look is generated once, then divided into memory-bounded blocks.
    rc,spacing,coarse,fine,look,power=model
    blocks=[slice(i,i+192) for i in range(0,len(rc),192)]
    shift=np.empty((len(times)-1,len(rc),2))
    quality=np.empty(shift.shape[:2])
    integer_max=0
    previous=[None]*len(blocks)
    for j,t in enumerate(times):
        image=look(t)
        for i,sl in enumerate(blocks):
            a=tuple(x[sl] for x in coarse)
            b=tuple(x[sl] for x in fine)
            cur=fft.fft2(image[a],axes=(1,2),workers=2)
            if j:
                sh,q,integer,_=measure.pair(previous[i],image,cur,b)
                shift[j-1,sl]=sh
                quality[j-1,sl]=q
                integer_max=max(integer_max,int(np.max(abs(integer))))
            previous[i]=(cur,image[b])
    assert np.isfinite(shift).all()
    info=dict(max_abs_coarse_px=integer_max,median_registration_correlation=float(np.median(quality)))
    return (times[1:]+times[:-1])*.5,core.complex_shift(shift,spacing),power,info

def run(args,manifest):
    for f,sha in manifest['evidence_sha256'].items():
        core.verify(args.replay/f,sha)
    sys.path.insert(0,str(args.replay.resolve()))
    import measure
    for d,v in manifest['dates'].items():
        ice=d=='20250602'
        archive=args.replay/(d+'.npz')
        core.verify(archive,v['npz_sha256'])
        image,=[args.root/r['relative_path'] for r in v['slc_files'] if r['relative_path'].endswith('.tif')]
        if args.mode!='geometry':
            for row in v['slc_files']:core.verify(args.root/row['relative_path'],row['sha256'])
        scene=measure.ice.Iceye(image.parent) if ice else measure.core.Scene(image)
        try:
            receipt={}
            for names,kind,template,en,pts,meta in geometry(measure,scene,ice):
                key=next(iter(names))+'_'+kind
                path=args.folder/(d+'_'+key+'.npz')
                print(d,key,len(en),meta['guard'],meta['shape'],flush=True)
                if args.mode=='geometry':continue
                model=tr.assemble(measure,scene,ice,pts,template)
                times=np.linspace(.25,.75,193)*scene.T
                time,track,power,quality=track_all(measure,model,times)
                k=measure.core.steering(scene,time,pts[:N])/.48
                packet=dict(time=time,track=track,power=power,k=k,rc=model[0],en=en,points=pts)
                if 'King' in names and kind!='expanded':
                    with np.load(archive,allow_pickle=False) as ar:
                        np.testing.assert_allclose(template,ar['lat_lon_hae'],atol=1e-9,rtol=0)
                        c=np.r_[0:N,len(template)-R:len(template)]
                        saved=core.complex_shift(ar['adjacent_shift'],ar['spacing'])[:,c]
                    delta=np.max(abs(saved-track[:,:N+R]))
                    if delta>1e-6:raise ValueError('King sentinel drift')
                    meta['king_max_track_delta_m']=float(delta)
                with path.with_suffix('.tmp').open('wb') as f:
                    np.savez_compressed(f,**packet)
                path.with_suffix('.tmp').replace(path)
                receipt[key]=dict(file=path.name,sha256=core.digest(path),targets=names,kind=kind,
                                  image=meta,quality=quality)
                tr.save(args.folder/(d+'_receipt.json'),receipt)
        finally:scene.f.close()
def ranks(f,r,p):
    focus,motion,brightness=[core.describe(np.asarray(v)) for v in (f,r,p)]
    n=focus['beaten']
    return dict(focus=focus,rms=motion,power=brightness,
                gate=bool(n>=31 and n>max(motion['beaten'],brightness['beaten'])))

def proximity(z):
    en=z['en']
    rc=np.floor(z['rc']).astype('int32')
    def which(j,g):
        if g=='base':return slice(N,N+R)
        index=0 if g=='center_of_target' else j
        return slice(N+R+index*R,N+R+(index+1)*R)
    out={}
    for group in ('base','center_of_target','individual'):
        if group!='base' and len(en)==N+R:continue
        cells=[]
        for j in range(N):
            idx=which(j,group)
            dist=np.linalg.norm(en[idx]-en[j],axis=1)
            off=abs(rc[idx]-rc[j])
            cells.append(dict(nearest_m=float(dist.min()),farthest_m=float(dist.max()),
                              same_pixel=int(np.sum((off==0).all(axis=1))),
                              nearest_px=float(np.linalg.norm(off,axis=1).min()),
                              mean_coarse_overlap=float(np.mean(np.maximum(128-off,0).prod(axis=1)/128**2)),
                              distinct_reference_pixels=len(np.unique(rc[idx],axis=0))))
        out[group]=cells
    return out

def evaluate(z,names):
    track=z['track']
    bases=track[:,N:N+R]
    atoms={key:np.exp(1j*z['k']*h) for key,h in names.items()}
    powers=z['power'][:N]
    shared=track[:,:N]
    out={key:{'base':core.rank_set(shared,atom,powers,bases)} for key,atom in atoms.items()}
    if track.shape[1]==N+R:return out
    local=track[:,N+R:].reshape(len(track),N,R)
    corrected,base_refs=core.reference_residual(shared,bases)
    base_factor=core.factor(base_refs,.25)
    y0,ref0=core.reference_residual(shared,local[:,0,:])
    chol0=core.factor(ref0,.25)
    rms=lambda y:np.sqrt(np.mean(abs(y)**2,axis=0))
    per_site={name:[] for name in LABELS[1:5]}
    for j in range(N):
        obs,refs=core.reference_residual(shared[:,j:j+1],local[:,j,:])
        chol=core.factor(refs,.25)
        per_site['individual'].append((obs,chol))
        per_site['center_of_target'].append((y0[:,j:j+1],chol0))
        per_site['base_subtract_local_cov'].append((corrected[:,j:j+1],chol))
        per_site['local_subtract_base_cov'].append((obs,base_factor))
    for key,atom in atoms.items():
        for group,arr in per_site.items():
            focus=np.array([core.score(obs,atom[:,j:j+1],factor)[0]
                            for j,(obs,factor) in enumerate(arr)])
            motion=np.array([rms(y)[0] for y,f in arr])
            out[key][group]=ranks(focus,motion,powers)
        out[key]['raw']=ranks(core.score(shared,atom,None),rms(shared),powers)
        a=out[key]['center_of_target']
        initial=core.rank_set(shared,atom,powers,local[:,0,:])
        for metric in ('focus','rms','power'):
            np.testing.assert_allclose(a[metric]['positions'],initial[metric]['positions'],rtol=3e-10,atol=1e-13)
            np.testing.assert_allclose(a[metric]['target'],out[key]['individual'][metric]['target'],rtol=3e-10)
    return out

def judge(args,manifest):
    proof={}
    results={name:{} for name in PICKS}
    checks={}
    for d in manifest['dates']:
        rec=core.read(args.folder/(d+'_receipt.json'))
        proof[d]={}
        checks[d]={}
        for k,entry in rec.items():
            path=args.folder/entry['file']
            core.verify(path,entry['sha256'])
            with np.load(path,allow_pickle=False) as z:
                obs=evaluate(z,entry['targets'])
                proof[d][k]=dict(**entry,distances=proximity(z))
                if 'King' in obs and entry['kind']!='expanded':
                    wins=obs['King']['base']['focus']['beaten']
                    assert wins==tr.RANK[d] and obs['King']['base']['gate']
                    checks[d]=dict(wins=wins,track_delta_m=entry['image']['king_max_track_delta_m'])
                for key,value in obs.items():
                    if entry['kind']=='old_base':
                        results[key].setdefault(d,{})['old_base']=value['base']
                    else:
                        results[key].setdefault(d,{}).update(value)
        assert checks[d]
    passes={}
    for key,by_date in results.items():
        assert set(by_date)==set(manifest['dates'])
        passes[key]={group:dict(transfer=all(v[group]['gate'] for d,v in by_date.items() if d!=SELECTION),
                               selection=by_date[SELECTION][group]['gate'],
                               ranks={d:[v[group][metric]['beaten'] for metric in ('focus','power','rms')]
                                      for d,v in by_date.items()}) for group in LABELS}
        print(key,passes[key]['individual'],flush=True)
    final=dict(inputs_sha256=core.digest(HERE/'references_plan.json'),
         code_sha256=core.digest(Path(__file__)),rank_order=['focus','power','corrected_rms'],
         sentinel=checks,verdicts=passes,scores=results,geometry=proof)
    tr.save(args.folder/'references_result.json',final)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path)
    parser.add_argument('--replay',type=Path,default=HERE.parent/'replay')
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--mode',choices=['geometry','measure','judge','all'],default='all')
    args=parser.parse_args()
    for file in ['references_lock.sha256','transfer_lock.sha256']:
        for row in (HERE/file).read_text().splitlines():
            sha,f=row.split()
            core.verify(HERE/f,sha)
    manifest=core.frozen_manifest()
    if args.mode in ('geometry','measure','all'):
        if not args.root:parser.error('Need --root with the SLC tree')
        if args.mode!='geometry':args.folder.mkdir(parents=True,exist_ok=True)
        run(args,manifest)
    if args.mode in ('judge','all'):judge(args,manifest)
