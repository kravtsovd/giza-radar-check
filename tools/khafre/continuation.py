"""Independent continuation and finite-depth-bin checks. See continuation_plan.json.
Uses the same measured offsets as score_plan.py. No survey file is read.
"""
import argparse
import hashlib
from pathlib import Path
import time
import json
import score_plan as first
from score_plan import np, focus, W, N, H, DATES, WAVELENGTHS, GAPS, DRAWS, HERE, M, write, check, sweep

PLAN,PNAME=(HERE/'continuation_plan.sha256').read_text().split()
check(HERE/PNAME,PLAN)
assert json.loads((HERE/PNAME).read_text())['previous_hash']==first.LOCK
TARGETS=(648,1200)
RULES=('exact_8','mean_21','maximum_21','lattice_21')
REPS=(0.,*DRAWS)


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def phases(y, k, dt, lam, i, depths, check_ols=False):
    # roof height moves a base-referenced prediction to the local fitted coordinate.
    step=2*np.pi*dt*(np.arange(N)-(N-1)/2)/lam
    z=(depths+H[i])/k
    out=np.empty(len(z))
    err=0.
    for begin in range(0,len(z),48):
        angle=z[begin:begin+48,None]*step
        val,_=focus.fits(y,angle,W)
        out[begin:begin+len(angle)]=np.maximum(0.,val.max(1))
        if check_ols:
            for j,idx in [(0,0),(len(angle)-1,N-W)]:
                sc,_=focus.direct(y,angle[j],W,idx)
                err=max(err,float(abs(sc-val[j,idx])))
    assert np.isfinite(out).all() and err<1.e-7
    return out,err


def grid(target,full=True):
    d=np.arange(-16,17) if full else np.array([0])
    exact = target + 8*d
    coarse = 21*(round(target/21)+d)
    window = target + 21*d[:,None] + np.arange(-10,11)
    all_z=np.unique(np.concatenate((exact,coarse,window.ravel())))
    w=np.searchsorted(all_z,window)
    def aggregate(v):
        return np.array([v[np.searchsorted(all_z,exact)],v[w].mean(1),
                         v[w].max(1),v[np.searchsorted(all_z,coarse)]])
    return all_z,aggregate


def measure(y, scale, dt, lam, target):
    all_z,reduce=grid(target)
    central,only=grid(target,False)
    profile=np.empty((len(REPS),len(RULES),8,33))
    peers=np.empty((len(RULES),32,8))
    t=dt*(np.arange(N)-(N-1)/2)
    phi=np.random.default_rng(610840).uniform(0,2*np.pi,8)
    error=0.
    for i in range(8):
        u=y[0,i]
        freq=(target+H[i])/(scale[0,i]*lam)
        wave=np.sqrt(np.mean(abs(u)**2))*np.exp(1j*(2*np.pi*freq*t+phi[i]))
        for rep,amp in enumerate(REPS):
            v,e=phases(u+amp*wave,scale[0,i],dt,lam,i,all_z,rep==0)
            profile[rep,:,i]=reduce(v)
            error=max(error,e)
            np.testing.assert_allclose(profile[rep,:,i,M],only(v[np.searchsorted(all_z,central)])[:,0],
                                       rtol=0,atol=1e-15)
        for j in range(32):
            v,e=phases(y[j+1,i],scale[j+1,i],dt,lam,i,central,j==0)
            peers[:,j,i]=only(v)[:,0]
            error=max(error,e)
    return profile,peers,error


def ranks(target,profile,peers,rule,original=False):
    assert profile.shape==(8,33) and peers.shape==(32,8)
    anchor=profile[:,M]
    summary=profile.mean(0)
    rank_h=int((peers.mean(1)>=summary[M]).sum())
    rank_d=int((np.delete(summary,M)>=summary[M]).sum())
    count=int((anchor>np.median(peers,axis=0)).sum())
    grid_step=8 if rule==0 else 21
    labels=(21*round(target/21) if rule==3 else target)+grid_step*np.arange(-16,17)
    result=dict(layout_at_least=rank_h,depth_at_least=rank_d,above_median=count,
                score=float(summary[M]),passed=(rank_h<=1 and rank_d<=1 and count>=6),
                best_depths=labels[summary==summary.max()])
    if original:
        result.update(mark_scores=anchor,median_control_by_mark=np.median(peers,axis=0),
                      layout_means=peers.mean(1),depth_means=summary)
    assert np.isclose(np.mean(anchor),summary[M],rtol=1e-14)
    return result


def scenario(work,date,gap):
    label=sweep.name(date,gap,850)
    src=work/(label+'_s2.npz')
    compare=work/('scores_'+label+'.npz')
    key=hashlib.sha256((PLAN+first.code_hash()+sha(Path(__file__))+sha(src)+sha(compare)).encode()).hexdigest()
    raw,ref,sc,dt,_=first.get_arrays(work,date,gap)
    with np.load(compare,allow_pickle=False) as f:
        assert str(f['key'])==first.code_hash()
        original=f['table'][0,0,:,:,0]
        injected=f['inject']
    parts={}
    start=time.monotonic()
    for orient in (0,1):
        y=raw[0,orient]-ref
        scale=sc[0,orient]
        for w,lam in enumerate(WAVELENGTHS):
            for target in TARGETS:
                one=f'{orient}_{w}_{target}'
                f=work/('extension_'+label+'_'+one+'.npz')
                if not f.exists():
                    profiles,peers,err=measure(y,scale,dt,lam,target)
                    tmp=f.with_suffix('.tmp.npz')
                    np.savez_compressed(tmp,key=key,part=one,profiles=profiles,peers=peers,err=err)
                    tmp.replace(f)
                with np.load(f,allow_pickle=False) as saved:
                    assert str(saved['key'])==key and str(saved['part'])==one
                    profiles,peers,err=saved['profiles'],saved['peers'],float(saved['err'])
                if target==648:
                    np.testing.assert_allclose(profiles[0,0],original[w,orient,0],atol=2e-10,rtol=0)
                    np.testing.assert_allclose(peers[0],original[w,orient,1:,:,M],atol=2e-10,rtol=0)
                    if w==0 and orient==0 and gap==GAPS[0]:
                        np.testing.assert_allclose(profiles[1:,0],injected,atol=2e-10,rtol=0)
                for r in range(len(RULES)):
                    scores=[ranks(target,p[r],peers[r],r,j==0 and orient==0 and w==0 and gap==GAPS[0])
                            for j,p in enumerate(profiles)]
                    parts[orient,w,target,r]=dict(scores=scores,error=err,
                           one_turn_W_m=float(np.median(scale[0]*lam/dt)/W),
                           one_turn_N_m=float(np.median(scale[0]*lam/dt)/N))
                print('case',date,gap,one,round(time.monotonic()-start,1),flush=True)
    return parts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--first-only',action='store_true')
    a=p.parse_args()
    if a.first_only:
        scenario(a.work,DATES[0],GAPS[0])
        return
    rows=[]
    for gap in GAPS:
        scenes={d:scenario(a.work,d,gap) for d in DATES}
        for key in scenes[DATES[0]]:
            orientation,w,target,r=key
            row=dict(gap_Hz=gap,orientation=orientation,wavelength_m=WAVELENGTHS[w],
                     depth_m=target,rule=RULES[r],by_date={d:scenes[d][key] for d in DATES})
            hits=[all(v['scores'][j]['passed'] for v in row['by_date'].values()) for j in range(len(REPS))]
            row.update(real_pass=hits[0],injected_pass=hits[1:],verdict='inconclusive' if not hits[-1]
                       else 'pass' if hits[0] else 'fail')
            rows.append(row)
    assert len(rows)==96
    passing=[i for i,x in enumerate(rows) if x['verdict']=='pass']
    common=[]
    for i in passing:
        partial=rows[i]
        if partial['depth_m']!=648:continue
        for j in passing:
            if rows[j]['depth_m']==1200 and all(rows[j][k]==partial[k] for k in
                                     ('gap_Hz','orientation','wavelength_m','rule')):
                common.append([i,j])
    write(a.work/'continuation.json',dict(plan=PLAN,code=sha(Path(__file__)),original_code=first.code_hash(),
          amplitudes=REPS,passing=passing,matched=common,rows=rows))
    print('entries',len(rows),'pass',passing,'same convention',common)


if __name__=='__main__':
    main()
