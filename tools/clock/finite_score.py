"""Apply the registered four-way transfer and brightness controls to both RF operators.
https://github.com/kravtsovd/giza-radar-check/issues/7#issuecomment-7669386734
The experiment uses earlier data and earlier choices. The results refer to aligned, coherent points.
"""
from finite_blocks import *
from finite import C,SHAPE


def load_bank(args,p,op):
    day=p.day
    store=args.work/'finite_blocks'
    pair=read(store/(day+'.json'))
    assert pair['program']==filehash(ROOT/'finite_blocks.py')
    assert pair['inputs']==filehash(args.work/'finite_pulse.json')
    out={}
    for lane in (0,1):
        for half in (0,1):
            tag=f'{day}_{METHODS[op]}_{lane}_{half}'
            path=store/(tag+'.npz')
            assert pair['checks'][tag]['sha256']==filehash(path)
            with np.load(path,allow_pickle=False) as z:
                out[lane,half]={k:z[k] for k in z.files}
    return pair,out


def sample(d,i,kind,level):
    v=slice(i*S,(i+1)*S)
    car=d['mean'][:N]
    energy=d['energy'][:N]
    q=d['q'][v]
    gr=d['g'][v]
    if kind is not None:
        car=car[CENTERS].copy()
        energy=energy[CENTERS].copy()
        gr=gr[:,CENTERS]
        q=q[:,CENTERS].copy()
        if kind=='fixed':car+=level
        else:
            j=KINDS.index(kind)
            a=slice((i*4+j)*NC,(i*4+j+1)*NC)
            car+=level*d['mean'][N:][a]
            energy+=abs(level)**2*d['energy'][N:][a]+2*(level*d['mutual'][a]).real
            q+=level[None,:,None,None,None]*d['controls'][v,...,j]
    assert np.min(abs(car))>0 and np.min(energy)>0
    return gr,(q/car[None,:,None,None,None]).real,abs(car)**2/energy


def predict(train,test):
    # Shrink the complex least-squares problem to its two real motion components.
    g,q,_=train
    h,r,power=test
    left,right=np.moveaxis(q,-1,0)
    u=g[...,0,0]
    v=g[...,0,1]
    w=g[...,1,1]
    det=u*w-v*v
    assert np.min(det)>0
    a=(w*left-v*right)/det
    b=(u*right-v*left)/det
    gain=a*(2*r[...,0]-h[...,0,0]*a-2*h[...,0,1]*b)+b*(2*r[...,1]-h[...,1,1]*b)
    return (gain*power[None,:,None,None]).transpose(0,2,3,1)


def transfer(bank,i,kind=None,levels=(None,None)):
    slots={(b,h):sample(d,i,kind,levels[b]) for (b,h),d in bank.items()}
    g=np.stack([predict(slots[b,h],slots[1-b,1-h]) for b,h in sorted(slots)])
    assert np.isfinite(g).all() and np.max(g)<1.+1.e-8
    return dict(each=g[:,0],means=g.mean(axis=0))


def evaluate(bank,levels,prior):
    measured=[]
    controls=[]
    for i,hz in enumerate(F):
        result=transfer(bank,i)
        for site,label in zip(CENTERS,PLAN['sites']):
            measured.append(dict(hz=hz,site=label,**native_detail(result,site)))
        for mag in FRACTIONS:
            for phase in [0,90,180]:
                addition=levels*mag*np.exp(1j*np.deg2rad(phase))
                for kind in KINDS:
                    u=transfer(bank,i,kind,addition)
                    for j,(site,label) in enumerate(zip(CENTERS,PLAN['sites'])):
                        decision=judge(u,j,result,site)
                        controls.append(dict(hz=hz,site=label,input=kind,fraction=mag,phase_deg=phase,call=decision,
                           positive_gain=u['means'][0,0,0,j]))
    changes=[]
    mx=0.
    for a,b in zip(measured,prior['measured'],strict=True):
        assert a['site']==b['site'] and a['hz']==b['hz']
        mx=max(mx,abs(a['gains']-np.array(b['gains'])).max())
        if a['call']!=b['call']:changes.append(dict(site=a['site'],hz=a['hz'],new=a['call'],old=b['call']))
    idx={(r['hz'],r['site'],r['input'],r['phase_deg'],10**(r['db']/20)):r['call'] for r in prior['controls']}
    compare={}
    for k in KINDS:
        a=[r for r in controls if r['input']==k and r['fraction']>=1]
        old=[idx[(r['hz'],r['site'],k,r['phase_deg'],r['fraction'])] for r in a]
        compare[k]=dict(count=len(a),changes=sum(r['call']!=v for r,v in zip(a,old)),
                        signed_changes=sum((r['call']=='signed')!=(v=='signed') for r,v in zip(a,old)))
    return dict(measured=measured,controls=controls,measured_changes=changes,max_gain_change=mx,control_changes=compare)


def direct(p,z,window,table,lane,j,i,mode,kind,phase,scale):
    # Recompute the two columns without node interpolation, centering real and imaginary values explicitly.
    spec=CubicSpline(p.grid,table,axis=0,extrapolate=False)
    site=CENTERS[j]
    feature=[]
    value=[]
    for a,b in zip(window[:-1],window[1:]):
        v=spec(p.scale[a:b])
        t=p.t[a:b]+p.clock(slice(a,b))[:,site]
        freq=F[i]
        pos=np.exp(Z*freq*t)
        q=v[:,:2*HALF].reshape(len(t),2,M,2)[:,:,i*S,:].copy()
        if mode==1:
            q[:,0,:]=v[:,2*HALF,None]
            q[:,1,:]=K*p.fc
        if mode==2:q=q.conj()
        A=q[:,:,0]*pos[:,None]
        B=q[:,:,1]*pos.conj()[:,None]
        x=np.stack([(A+B)*.5,(A-B)*(-.5j)],axis=2)
        x[:,0]*=1j
        y=z[a:b,site].astype(complex)
        if kind is not None:
            if kind=='fixed':u=1.
            elif kind=='amplitude':
                am=v[:,HALF:2*HALF].reshape(len(t),M,2)[:,i*S,:]
                positive=pos*np.exp(1j*INJECT_PHASE)
                u=1+.5*MOTION/1j*(am[:,0]*positive-am[:,1]*positive.conj())
            else:
                co=v[:,2*HALF+1:].reshape(len(t),2,L,len(ORD))[:,int(kind!='frozen'),i,:]
                if kind=='reverse':co=co.conj()
                u=(co*np.exp(1j*(np.angle(pos)+INJECT_PHASE)[:,None]*ORD)).sum(axis=1)
            y+=scale[lane,j]*np.exp(1j*np.deg2rad(phase))*u
        value.append(y)
        feature.append(x-x.mean(axis=0))
    mu=np.concatenate(value).mean()
    return mu*np.concatenate(feature),np.concatenate([a-a.mean() for a in value])


def verify(p,fields,windows,z,levels,bank):
    errors=[]
    for j,i,mode,kind,phase,gain,slot in [
        (0,0,0,None,0,1,(0,0)),(7,7,0,'signed',90,1,(0,0)),
        (3,4,2,'reverse',180,.1,(1,0)),(1,2,1,'frozen',0,10,(1,1)),
        (4,3,0,'amplitude',90,1,(0,1)),(2,5,0,'fixed',180,10,(0,1))]:
        a=levels*gain
        x=transfer(bank,i,kind,a*np.exp(1j*np.deg2rad(phase)))
        got=x['each'][sorted(bank).index(slot),mode,:,j if kind else CENTERS[j]]
        b,h=slot
        left,v=direct(p,z[b],windows[h],fields[b],b,j,i,mode,kind,phase,a)
        right,w=direct(p,z[1-b],windows[1-h],fields[1-b],1-b,j,i,mode,kind,phase,a)
        for k in (0,1):
            A=left[:,k]
            fit=np.linalg.lstsq(np.vstack([A.real,A.imag]),np.r_[v.real,v.imag],rcond=None)[0]
            future=right[:,k,0]*fit[0]+right[:,k,1]*fit[1]
            ref=1.-np.sum(abs(w-future)**2)/np.sum(abs(w)**2)
            errors.append(dict(site=PLAN['sites'][j],hz=F[i],mode=MODES[mode],input=kind or 'measured',
                   fraction=gain if kind else 0,training=slot,amplitude=bool(k),reported=got[k],direct=ref,error=abs(got[k]-ref)))
    peak=max(d['error'] for d in errors)
    assert peak<1.e-7,peak
    return errors

def tally(rows,scale,hz=None):
    stat={}
    for k in KINDS:
        pool=[u['call'] for u in rows if u['fraction']==scale and u['input']==k and (hz is None or u['hz']==hz)]
        n=len(pool)
        assert n==(384 if hz is None else 48)
        stat[k]={z:pool.count(z) for z in MODES+['none']}
    return dict(count=n,fraction=scale,calls=stat,valid=(stat['signed']['signed']>=.9*n and max(stat[k]['signed'] for k in KINDS[1:])<=.05*n))


def combined(records):
    out={}
    for key in METHODS:
        q=[v[key] for v in records.values()]
        rows=[row for d in q for row in d['controls']]
        calls={}
        for mode in MODES:
            a,b=[[(r['site'],r['hz']) for r in d['measured'] if r['call']==mode] for d in q]
            calls[mode]=dict(first=a,second=b,both=sorted(set(a)&set(b)))
        out[key]=dict(measured=calls,summary=[tally(rows,x) for x in FRACTIONS],
            by_frequency={str(hz):[tally(rows,x,hz) for x in FRACTIONS] for hz in F})
    exact=[]
    for day,entry in records.items():
        a,b=[entry[k] for k in METHODS]
        for source in ['measured','controls']:
            diff=[]
            for i,(x,y) in enumerate(zip(a[source],b[source],strict=True)):
                for f in ('site','hz','input','fraction','phase_deg'):
                    assert x.get(f)==y.get(f)
                if x['call']!=y['call']:
                    diff.append(dict(index=i,first=x['call'],second=y['call']))
            exact.append(dict(day=day,source=source,n=len(a[source]),different=diff))
    return dict(operators=out,operator_comparison=exact)


def run(args):
    rows={}
    result=dict(plan=filehash(SPEC),finite_spectrum=filehash(args.work/'finite_pulse.json'),
        geographic_vacuum=filehash(args.work/'geo_vacuum.json'),operators=METHODS,
        program=filehash(Path(__file__)),amplitudes=FRACTIONS,law=MODES,inputs=KINDS,
        interpretation='Gains in every original row are ordered by lower first, lower last, upper first, upper last. Each predicts the other half and band. Columns are signed, frozen, reversed. Final axis compares phase and amplitude. Offsets and neighbors use the mean of the four predictions.')
    for day in DAYS:
        p,source,z,table,windows,levels=sources(args,day)
        prior=read(args.work/'geo_vacuum.json')['inputs'][day]
        rows[day]=dict(source=source)
        for op,key in enumerate(METHODS):
            receipt,bank=load_bank(args,p,op)
            assert receipt['record']==source and np.array_equal(receipt['control_gain_median'],levels)
            rows[day]['receipt']=receipt
            out=evaluate(bank,levels,prior)
            print(day,key,'changes',out['measured_changes'],'peak',out['max_gain_change'],flush=True)
            out['verification']=verify(p,table[:,op],windows,z,levels,bank)
            print('direct',max(x['error'] for x in out['verification']),flush=True)
            rows[day][key]=out
    summary=combined(rows)
    for key in METHODS:
        u=summary['operators'][key]
        print(key,u['measured'],[t['calls']['signed']['signed'] for t in u['summary']])
    result.update(summary=summary,records=rows)
    save(args.work/'finite_score.json',result)


if __name__=='__main__':
    parser=ArgumentParser()
    for key in ['work','raw','root']:parser.add_argument('--'+key,type=Path,required=True)
    run(parser.parse_args())

