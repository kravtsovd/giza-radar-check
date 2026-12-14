"""Polarization sensitivity after tracking on the original two cohorts.
Plan https://github.com/kravtsovd/giza-radar-check/issues/25#issuecomment-7684768050. Only measures recovery of an artificial tone.
No archaeological depths are loaded by this program.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from optical_dose import DAYS,digest

# use measured finite-sample RMS, since small phase spans can change a line's power.
SHAPES=('circle','ellipse_0.30','along','range')
LEVELS=('0.1','0.3','1','3')
CONDITIONS=[('off','0')]+[(s,v) for s in SHAPES for v in LEVELS]
DEST=[5.25,12.25,19.25,28.25]


def simulate(work,n,day):
    import core,sites,predict
    src=work/(day+'.npz')
    saved=work/(day+'_profiles.npz')
    for f in (src,saved):
        assert digest(f)==f.with_suffix('.sha256').read_text().split()[0]
    with np.load(src,allow_pickle=False) as f:
        assert str(f['signature'])==json.loads((work/day/'audit.json').read_text())['signature']
        raw,sc,spacing,dt,ids=f['raw'][0],f['scale'][0],f['spacing'],float(f['dt']),f['ids'].tolist()
    assert raw.shape==(n,35,1701,5)
    with np.load(saved,allow_pickle=False) as cache:
        prior={k:cache['center_'+k] for k in ('open','primary','injected')}
    time=(np.arange(sites.N)-(sites.N-1)/2)*dt
    phi=np.random.default_rng(771021).uniform(0,2*np.pi,n)
    out=np.zeros((len(CONDITIONS),2,n,200))
    err=0.
    ms=lambda q:np.sqrt(np.mean(abs(q)**2,axis=1))[:,None]
    for i,r in enumerate(raw):
        y=predict.focus.correct(dict(raw=r,spacing=spacing))
        s=sc[i,:15]
        init=ms(y)
        angle=2*np.pi*DEST[i%4]*time[None,:]/(s[:,None]*predict.LAM)+phi[i]
        circle=np.exp(1j*angle)
        stim={'circle':circle,'along':circle.real,'range':1j*circle.imag,
              'ellipse_0.30':circle.real+.3j*circle.imag}
        for j,(key,gain) in enumerate(CONDITIONS):
            if j:
                amplitude=float(gain)*init
                add=amplitude*stim[key]
                if key!='circle':add/=ms(stim[key])
                err=max(err,float(abs(ms(add)-amplitude).max()))
                adjusted=y+add
            else:adjusted=y
            z,_=predict.fit(adjusted,s,dt)
            for m,k in enumerate(['open','b0.3_p5']):
                out[j,m,i]=predict.central(z[k])
        for a,b,k in [(0,0,'open'),(0,1,'primary'),(4,1,'injected')]:
            np.testing.assert_allclose(out[a,b,i],prior[k][i],rtol=1e-7,atol=1e-9)
        if i%5==0:print(n,day,i+1,flush=True)
    assert err<1e-13 and np.isfinite(out).all()
    receipt=dict(ids=ids,day=day,n=n,input_sha256=digest(src),profile_sha256=digest(saved),rms_error_m=err,
        zero_error_max=float(abs(out[0,0]-prior['open']).max()),control_error_max=float(abs(out[4,1]-prior['injected']).max()))
    return out,receipt


def peaks(series):
    answers=[]
    for y in series:
        ties=np.flatnonzero(y==y.max())
        answers.append(float((ties[(len(ties)-1)//2]+1)*.25) if y.max()>0 else None)
    return answers


def count(a):
    return sum(int(p is not None and abs(p-DEST[i%4])<=3) for i,p in enumerate(a))


def summarize(x):
    v=x.max(axis=-1,keepdims=True)
    a=np.divide(x,v,out=np.zeros_like(x),where=v>0)
    answers=[]
    for j,(shape,level) in enumerate(CONDITIONS):
        r=dict(shape=shape,rms=float(level))
        for k,name in enumerate(['open','gated']):
            values=peaks(np.median(a[:,j,k],axis=0))
            blocks=[peaks(z) for z in a[:,j,k]]
            r[name]=dict(hits=count(values),nulls=values.count(None),n=len(values),
                by_day_hits=[count(b) for b in blocks],estimates_m=values)
        answers.append(r)
    return answers


def report(path,n,cache):
    info=[]
    arrays=[]
    for day in DAYS:
        dest=cache/('polar_'+str(n)+'_'+day+'.npz')
        if not dest.exists():
            block,receipt=simulate(path,n,day)
            with dest.with_suffix('.part').open('wb') as f:
                np.savez_compressed(f,data=block,info=json.dumps(receipt),code=digest(Path(__file__)))
            dest.with_suffix('.part').replace(dest)
        with np.load(dest,allow_pickle=False) as f:
            assert str(f['code'])==digest(Path(__file__))
            receipt=json.loads(str(f['info']))
            assert receipt['day']==day and receipt['n']==n and receipt['input_sha256']==digest(path/(day+'.npz'))
            assert receipt['profile_sha256']==digest(path/(day+'_profiles.npz'))
            arrays.append(f['data'])
            info.append(receipt)
    assert info[0]['ids']==info[1]['ids']==info[2]['ids']
    return dict(checks=info,tests=summarize(np.stack(arrays)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for a in ('second','third','cache','out'):p.add_argument('--'+a,type=Path,required=True)
    args=p.parse_args()
    args.cache.mkdir(exist_ok=True,parents=True)
    result=dict(plan='https://github.com/kravtsovd/giza-radar-check/issues/25#issuecomment-7684768050',
        note='25 cm grid, 3 m tolerance. Four targets cycle in roster order. Complex tracks after tracking and flank correction. Only artificial recovery is evaluated.',
        definition='Rotation by complex exponent. Along is cosine on component one. Range is sine on component two. Ellipse has 0.30 coefficient on the sine. Equal RMS per channel pair over the 1701 samples.',
        targets_cycle_m=DEST,second=report(args.second,80,args.cache),third=report(args.third,55,args.cache))
    args.out.write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    for a,b in zip(result['second']['tests'],result['third']['tests']):
        print(a['shape'],a['rms'],*[str(r['open']['hits'])+'/'+str(r['gated']['hits']) for r in (a,b)])
