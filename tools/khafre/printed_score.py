"""Evaluate the two displayed depths at the locations recovered from the drawings.

Input definition and rule in printed_plan.json. See printed_extract.py for the image step.
With --tables no radar or intermediate measurements are needed. Run from a clean process.
"""
import argparse
import hashlib
from contextlib import contextmanager
from pathlib import Path
import time
import printed_extract as find
import score_plan as score
from printed_extract import g, np, write, DATES, GAPS, MAPPING, SURFACE, SHAPE, OLD, sweep, LOCK
from score_plan import WAVELENGTHS, DRAWS, M, N, focus, W
from itertools import product

CENTERS=(648,1200)
FILTER=('open','axis')
GRID=(len(GAPS),len(MAPPING),len(SURFACE),len(CENTERS),len(WAVELENGTHS),len(FILTER))
assert int(np.prod(GRID))==144 and (W,N,M)==(1300,1701,16)


def digest():
    h=hashlib.sha256((find.digest()+score.code_hash()).encode())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


@contextmanager
def levels(h,z):
    # reuse the published calculation. Only the two geometry arrays change.
    old_h,old_z=score.H,score.DEPTH
    score.H=h
    score.DEPTH=z+8*np.arange(-M,M+1)
    try:
        yield
    finally:
        score.H=old_h
        score.DEPTH=old_z


def read(work,date,gap):
    name=sweep.name(date,gap,850)
    with np.load(work/(name+'.npz'),allow_pickle=False) as f:
        assert str(f['key'])==find.digest() and str(f['plan'])==LOCK and float(f['gap'])==gap
        raw=f['raw'][f['inv']]
        scale=f['scale']
        h=f['extra']
        spacing=f['spacing']
        dt=float(f['dt'])
    assert h.shape==SHAPE and raw.shape==(OLD+np.prod(SHAPE),N,5)
    assert scale.shape==(len(raw),)
    np.testing.assert_array_equal(h,np.broadcast_to(h[:,:,0:1,:],SHAPE))
    assert np.all(h>=0) and h[:,1].max()==0.
    med=focus.geometric_median(raw[:32,:,:2].transpose(1,0,2))
    factor=np.array([spacing[0],1j*spacing[1]])
    v=np.einsum('ijk,k->ij',raw[32:,:,:2],factor)-np.einsum('ik,k->i',med,factor)
    return (v[8:].reshape(*SHAPE,N),scale[OLD:].reshape(SHAPE),h[:,:,0,:],dt,v[:8],scale[32:OLD])


def positive(y,k,h,dt,z,amp):
    t=dt*(np.arange(N)-(N-1)/2)
    freq=(z+h)/(k*.24)
    phi=np.random.default_rng(610840).uniform(0,2*np.pi,8)
    rms=np.sqrt(np.mean(abs(y)**2,axis=1))
    return y+amp*rms[:,None]*np.exp(1j*(2*np.pi*freq[:,None]*t[None,:]+phi[:,None]))


def compute(work,previous,date,gap):
    name=sweep.name(date,gap,850)
    dest=work/('score_'+name+'.npz')
    code=digest()
    if dest.exists():
        with np.load(dest,allow_pickle=False) as q:
            assert str(q['key'])==code
            return q['cube'],q['added'],q['shuffled'],q['qa']
    y,k,h,dt,old,scale_old=read(work,date,gap)
    prior,err=score.scores(old,scale_old,dt,.24,True,whole=False,check_fit=True)
    checks=[err]
    agreement=-1.
    if previous is not None:
        with np.load(previous/('scores_'+name+'.npz'),allow_pickle=False) as v:
            assert str(v['key'])==score.code_hash()
            orig=v['table'][0,0,0,0,:2,0]
        agreement=float(abs(prior-orig).max())
        print('Old result',name,agreement,flush=True)
        assert agreement<1.e-6
    cube=np.full((*GRID[1:],33,8,33),np.nan)
    added=np.zeros((2,len(DRAWS),8,33))
    shuffled=np.zeros((2,33,8,33))
    perm=np.random.default_rng(538813+int(date)).permutation(N)
    t0=time.monotonic()
    for m,p,l in product(range(3),range(2),range(2)):
        a,b,extra=y[m,p],k[m,p],h[m,p]
        center=CENTERS[l]
        with levels(extra,center):
            for i,wave in enumerate(WAVELENGTHS):
                val,e=score.scores(a,b,dt,wave,True,whole=False,check_fit=True)
                checks.append(e)
                cube[m,p,l,i]=val
            if m==p==0 and gap==GAPS[0]:
                sh,e=score.scores(a[:,:,perm],b,dt,.24,True,whole=False,check_fit=True)
                checks.append(e)
                shuffled[l]=sh[0]
                for j,amp in enumerate(DRAWS):
                    v=positive(a[0],b[0],extra,dt,center,amp)
                    if l==0: np.testing.assert_allclose(v,score.injection(a[0],b[0],dt,amp),atol=1e-15,rtol=0.)
                    mix,er=score.scores(v,b[0],dt,.24,True,whole=False,check_fit=True)
                    checks.append(er)
                    added[l,j]=mix[0]
        print('Evaluated',name,m,p,center,round(time.monotonic()-t0,2),flush=True)
    assert np.isfinite(cube).all()
    qa=np.array([max(checks),agreement])
    find.save(dest,key=code,cube=cube,added=added,shuffled=shuffled,qa=qa)
    return cube,added,shuffled,qa


def build(work,previous,output):
    dates=[]
    for day in DATES:
        blocks=[compute(work,previous,day,gap) for gap in GAPS]
        dates.append([np.stack([r[0] for r in blocks]),blocks[0][1],blocks[0][2],np.stack([r[3] for r in blocks])])
    cube,added,shuffled,qa=map(np.stack,zip(*dates))
    find.save(output,key=digest(),plan=LOCK,cube=cube,added=added,shuffled=shuffled,qa=qa)


def all_layouts(t):
    assert t.shape==(3,33,8,33)
    mean=t.mean(-2)
    spatial=mean[:,:,M]
    h=(spatial[:,None,:]>=spatial[:,:,None]).sum(-1)-1
    d=(mean>=spatial[:,:,None]).sum(-1)-1
    v=t[:,:,:,M]
    c=np.stack([np.median(np.delete(v,k,axis=1),axis=1) for k in range(v.shape[1])],axis=1)
    a=(v>c).sum(-1)
    tally=np.stack([h,d,a],axis=-1)
    return tally,((h<=1)&(d<=1)&(a>=6))


def analyze(path):
    with np.load(path,allow_pickle=False) as v:
        assert str(v['plan'])==LOCK
        cube,added,shuffle,qa=[v[k] for k in ('cube','added','shuffled','qa')]
        code=str(v['key'])
    assert cube.shape==(3,*GRID,33,8,33)
    assert added.shape==(3,2,len(DRAWS),8,33) and shuffle.shape==(3,2,33,8,33)
    assert qa.shape==(3,2,2) and qa[...,0].max()<1e-7
    for v in (cube,added,shuffle):assert np.isfinite(v).all() and 0<=v.min()<=v.max()<1+1e-9
    records=[]
    headline={}
    passes=[]
    for idx in np.ndindex(GRID):
        b,m,p,l,i,a=idx
        t=cube[(slice(None),)+idx]
        setup=dict(gap_hz=GAPS[b],layout=MAPPING[m],projection=SURFACE[p],depth_m=CENTERS[l],
                   wavelength_m=WAVELENGTHS[i],ellipse=FILTER[a])
        counts,ok=all_layouts(t)
        with levels(np.zeros(8),CENTERS[l]):
            verdict=score.cross(t)
            assert bool(ok[:,0].all())==verdict['passed']
            assert np.array_equal(counts[:,0],[[s['layout_at_least'],s['depth_at_least'],s['above_spatial_median']] for s in verdict['by_date'].values()])
            if b==m==p==i==a==0:
                rr=score.reassignment(t)
                np.testing.assert_array_equal(counts.transpose(1,0,2),np.array(rr['scores']))
                pos={}
                for j,amp in enumerate(DRAWS):
                    boosted=t.copy()
                    boosted[:,0]=added[:,l,j]
                    pos[str(amp)]=score.cross(boosted)
                headline[str(CENTERS[l])]=dict(nominal=verdict,injected=pos,
                        shuffled=score.cross(shuffle[:,l]),
                        diagnostic_valid=pos['3.0']['passed'])
        passes.append(ok)
        records.append(dict(**setup,counts=counts[:,0],passes=bool(ok[:,0].all()),
                       layouts_passing_all_dates=np.where(ok.all(axis=0))[0],
                       by_layout=counts.transpose(1,0,2)))
    p=np.stack(passes)
    assert p.shape==(144,3,33)
    return dict(plan=LOCK,computed_with=code,dates=DATES,qa=qa,
            qa_order='date then gap, max independent OLS error and max difference in eight old scores (-1 if skipped)',
            tables='cube axes are date, gap, layout reading, projection, level, wavelength, filtering, placement, mark, tested depth. added axes are date, level, amplitude, mark, tested depth. shuffled axes are date, level, placement, mark, tested depth.',
            table_values=dict(gaps=GAPS,layouts=MAPPING,projections=SURFACE,depths=CENTERS,
                       wavelengths=WAVELENGTHS,filters=FILTER,amplitude=DRAWS,step_m=8,
                       placement_zero='candidate',depth_index_16='indicated level'),
            shape=GRID,settings=len(records),passed=p[:,:,0].all(1).sum(),by_date=p[:,:,0].sum(axis=0),
            passing_all_by_placement=p.all(axis=1).sum(axis=0),
            passing_per_date_by_placement=p.sum(axis=0),headline=headline,
            reading='For each placement, then each date, the numbers are the count of layouts at least as strong, count of depths at least as strong and count of marks above their respective control median.',
            records=records)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work',type=Path)
    ap.add_argument('--previous',type=Path)
    ap.add_argument('--tables',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if args.work:build(args.work,args.previous,args.tables)
    result=analyze(args.tables)
    write(args.out,result)
    print('Total',result['settings'],'passed',result['passed'],'per date',result['by_date'])
    for k,x in result['headline'].items():
        numbers=lambda v:[[a['layout_at_least'],a['depth_at_least'],int(a['above_spatial_median'])] for a in v['by_date'].values()]
        print(k,numbers(x['nominal']),numbers(x['shuffled']),[t['passed'] for t in x['injected'].values()])

