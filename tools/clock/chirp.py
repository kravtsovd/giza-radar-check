"""A physical sign test between disjoint RF lanes on already inspected records.
https://github.com/kravtsovd/giza-radar-check/issues/7#issuecomment-7667319413
Use a simple LFM group-delay model. The full radar processing operator is unknown.
"""
from time import monotonic
from scipy.linalg.blas import dgemm
from motion_io import (ROOT,read,filehash,json,np,Path,ArgumentParser,DAYS,bins,
                       CENTERS,PLAN,INJECT_PHASE,unpack)
from carrier import inputs
from native import getscene,C,hann
from direction import tree,CAP

SPEC=ROOT/'chirp-plan.json'
assert filehash(SPEC)=='00153760b401d39b95c6550b0560895e41dd3a6b0e1aca058cfe761b9f4ca502'
F=np.array(read(SPEC)['hz'])
OFF=np.r_[0,PLAN['off_hz']]
ALL=(F[:,None]+OFF).ravel()
MODES=['signed','frozen','reverse']
KINDS=MODES+['amplitude','fixed']
K=4*np.pi/(1000*C)
N=264
NS=len(F)*4
PRESS=np.array([1.,0.,-1.])


def model(t,scale,rf,window,center,slope,q,check=False):
    # after projection, a fixed image band sweeps a pulse-dependent range of transmitted frequencies. Move that RF interval back before assigning the time within the chirp.
    v,weight=np.polynomial.legendre.leggauss(q)
    weight*=.5*(1+np.cos(np.pi*v))
    weight/=np.sum(weight)
    freq=(rf+v[None,:]*(window/2))/scale[:,None]
    frac=(freq-center)/slope
    factor=freq*K
    # Smooth in frequency, even for the largest probe. Evaluate the linearized pair on the entire grid.
    ch=np.zeros((len(t),len(ALL)),complex)
    for j in range(q):
        ch+=weight[j]*factor[:,j,None]*np.exp(2j*np.pi*frac[:,j,None]*ALL)
    dc=(rf*K)/scale[:,None]
    phase=np.exp((2j*np.pi*t[:,None])*ALL)
    design=np.stack([phase*ch,phase*dc,phase*ch.conj()],axis=2)
    real=np.stack([design.real,design.imag],axis=-1)
    controls=waves(t,factor,frac,weight)
    return real,controls


def waves(t,factor,frac,weight):
    z=np.zeros((len(t),len(F),4),complex)
    phase=(2*np.pi*t[:,None])*F+INJECT_PHASE
    for j,a in enumerate(weight):
        angle=2*np.pi*frac[:,j,None]*F
        w=.1*factor[:,j,None]
        positive=w*np.sin(phase+angle)
        z[:,:,0]+=a*np.exp(1j*positive)
        z[:,:,1]+=a*np.exp(1j*w*np.sin(phase))
        z[:,:,2]+=a*np.exp(1j*w*np.sin(phase-angle))
        z[:,:,3]+=a*(1.+positive)
    return z.reshape(len(t),-1)


def tabulate(scale,rf,window,center,slope):
    # Interpolate only the slowly varying complex lane response, never the pulse phase or a radar sample.
    grid=np.linspace(scale.min(),scale.max(),513)
    grid[-1]=scale.max()
    x,_=model(np.zeros(len(grid)),grid,rf,window,center,slope,16)
    phasor=x[:,:,0,0]+1j*x[:,:,0,1]
    return grid,phasor


def block(t,scale,rf,window,center,slope,table):
    grid,ch=table
    r=(scale-grid[0])*((len(grid)-1)/(grid[-1]-grid[0]))
    ix=np.minimum(r.astype(int),len(grid)-2)
    assert ix.min()>=0 and np.max(r)<=len(grid)-1+1.e-8
    a=(r-ix)[:,None]
    response=(1.-a)*ch[ix]+a*ch[ix+1]
    ph=np.exp((2j*np.pi*t[:,None])*ALL)
    x=np.stack([response*ph,ph*(rf*K/scale[:,None]),response.conj()*ph],axis=-1)
    v,w=np.polynomial.legendre.leggauss(10)
    w*=.5*(1+np.cos(np.pi*v))
    w/=w.sum()
    ghz=(rf+v[None,:]*(window/2))/scale[:,None]
    wv=waves(t,ghz*K,(ghz-center)/slope,w)
    return np.stack([x.real,x.imag],axis=3),wv


def check_lanes(t,scale,rf,width,center,slope,table,step,ncol):
    # At actual valid rows compare both quadrature and interpolation to the extracted discrete Hann weights.
    a,z=block(t,scale,rf,width,center,slope,table)
    b,y=model(t,scale,rf,width,center,slope,32)
    errors=[float(np.max(abs(a-b))),float(np.max(abs(z-y)))]
    indices=np.arange(ncol)-ncol//2
    full=center+indices*step
    disagreement=0.
    for j,k in enumerate(scale):
        d=(full*k-rf)/(width/2)
        sel=abs(d)<1.
        wt=hann(d[sel])
        wt/=sum(wt)
        freq=full[sel]
        lag=(freq-center)/slope
        coef=freq*K
        for h,sign in enumerate(PRESS):
            v=np.exp((2j*np.pi*(t[j]+sign*lag))[:,None]*ALL)
            u=np.einsum('i,ij->j',coef*wt,v)
            disagreement=max(disagreement,float(np.max(abs(u-a[j,:,h,0]-1j*a[j,:,h,1]))))
        direct=waves(np.array([t[j]]),coef[None,:],lag[None,:],wt)
        disagreement=max(disagreement,float(np.max(abs(direct[0]-z[j]))))
    assert max(errors+[disagreement])<5.e-6,(errors,disagreement)
    return dict(linear=errors[0],nonlinear=errors[1],discrete=disagreement)


def compress(t,z,scale,edges,setting):
    total=N+NS
    q=np.zeros((len(ALL),3,2,total),complex)
    g=np.zeros((len(ALL),3,2,2))
    avg=np.zeros(total,complex)
    energy=np.zeros(total)
    prod=np.zeros((len(CENTERS),NS),complex)
    for a,b in zip(edges[:-1],edges[1:]):
        x,added=block(t[a:b],scale[a:b],*setting)
        x-=x.mean(axis=0)
        g+=np.einsum('nmli,nmlj->mlij',x,x)
        y=np.empty((b-a,total),complex,order='F')
        y[:,:N]=z[a:b]
        y[:,N:]=added
        avg+=y.sum(axis=0)
        y-=y.mean(axis=0)
        energy+=np.einsum('ij,ij->j',y,y.conj()).real
        prod+=np.einsum('ij,ik->jk',y[:,CENTERS].conj(),y[:,N:])
        yy=np.asfortranarray(np.column_stack([y.real,y.imag]))
        lr=dgemm(1.,x.reshape(b-a,-1).T,yy)
        q+=(lr[:,:total]+1j*lr[:,total:]).reshape(q.shape)
    return dict(g=g.reshape(len(F),len(OFF),3,2,2),q=q.reshape(len(F),len(OFF),3,2,total),
                mean=avg/(edges[-1]-edges[0]),energy=energy,prod=prod)

def moments(d,i,kind,level):
    h=d['q'][i]
    g=d['g'][i]
    if kind is None:
        c=d['mean'][:N]
        ea=d['energy'][:N]
        h=h[...,:N]
    else:
        c=d['mean'][CENTERS].copy()
        ea=d['energy'][CENTERS].copy()
        left=h[...,CENTERS]
        if kind=='fixed':
            c+=level
        else:
            j=i*4+KINDS.index(kind)
            c+=level*d['mean'][N+j]
            ea+=abs(level)**2*d['energy'][N+j]+2*(level*d['prod'][:,j]).real
            left+=h[...,N+j,None]*level
        h=left
    assert np.min(ea)>0 and np.min(abs(c))>0
    return dict(g=g,q=h,carrier=c,energy=ea)


def predict(train,test):
    # Each column of the real design is in radians per millimeter. Apply the training displacement to a different RF band and disjoint pulses.
    r=train['q']/train['carrier']
    v=test['q']/test['carrier']
    factor=abs(test['carrier'])**2/test['energy']
    models=[]
    for left,right in [(r.imag,v.imag),(r.real,v.real)]:
        pair=np.linalg.solve(train['g'],left)
        new=np.einsum('flij,fljn->flin',test['g'],pair)
        score=np.sum((2*right-new)*pair,axis=2)*factor
        models.append(score)
    return np.stack(models,axis=2)


def transfer(bank,i,kind=None,level=(None,None)):
    moments_by_side={(b,k):moments(d,i,kind,level[b]) for (b,k),d in bank.items()}
    gain=np.stack([predict(s,moments_by_side[1-b,1-k]) for (b,k),s in sorted(moments_by_side.items())])
    assert np.isfinite(gain).all()
    return dict(each=gain[:,0,:,:,:],means=gain.mean(axis=0))


def judge(response,j,native,site):
    passes=[]
    scores=response['means']
    phase=scores[0,:,0,j]
    amp=scores[0,:,1,j]
    for mode in range(3):
        p=phase[mode]
        neighbors=native['means'][0,mode,0,site+1:site+33]
        assert len(neighbors)==32
        call=bool(min(response['each'][:,mode,0,j])>0 and p>amp[mode] and
                  p>max(np.delete(phase,mode)) and np.all(p>scores[1:,mode,0,j]) and np.sum(p>neighbors)>=31)
        if call:passes.append(MODES[mode])
    assert len(passes)<=1
    return passes[0] if passes else 'none'


def native_detail(result,site):
    scores=result['means']
    return dict(gains=result['each'][:,:,:,site],phase=scores[0,:,0,site],amplitude=scores[0,:,1,site],
                spatial=scores[0,:,0,site+1:site+33],offsets=scores[1:,:,0,site],
                call=judge(result,site,result,site))


def evaluate(bank,levels):
    native=[]
    controls=[]
    for i,hz in enumerate(F):
        base=transfer(bank,i)
        for site,name in zip(CENTERS,PLAN['sites']):
            native.append(dict(hz=hz,site=name,**native_detail(base,site)))
        for kind in KINDS:
            for db in [0,20]:
                for deg in (0,90,180):
                    extra=levels*10**(db/20)*np.exp(1j*np.deg2rad(deg))
                    check=transfer(bank,i,kind,extra)
                    for j,(site,name) in enumerate(zip(CENTERS,PLAN['sites'])):
                        controls.append(dict(hz=hz,site=name,input=kind,db=db,phase_deg=deg,
                            phase=check['means'][0,:,0,j],call=judge(check,j,base,site)))
    return native,controls


def explicit(t,z,edges,scale,setting,site,kind,level,i,mode):
    # Independent least-squares comparison on the actual samples including the nonlinear control.
    parts=[]
    vals=[]
    for a,b in zip(edges[:-1],edges[1:]):
        x,v=block(t[a:b],scale[a:b],*setting)
        parts.append(x[:,len(OFF)*i,mode])
        vals.append(z[a:b,site].astype(complex)+level*v[:,4*i+kind])
    avg=np.concatenate(vals).mean()
    x=np.vstack([p-p.mean(axis=0) for p in parts])
    y=np.concatenate([v-v.mean() for v in vals])
    return avg,x,y


def crosscheck(bank,t,z,windows,scale,settings,levels):
    errs=[]
    for i,si,mode,kind in [(0,0,0,0),(7,7,2,3)]:
        c=levels*1j
        site=CENTERS[si]
        got=transfer(bank,i,KINDS[kind],c)['each'][0,mode,:,si]
        r,a,x=explicit(t,z[0],windows[0],scale,settings[0],site,kind,c[0,si],i,mode)
        s,b,y=explicit(t,z[1],windows[1],scale,settings[1],site,kind,c[1,si],i,mode)
        for j,rot in enumerate([1j,1.]):
            design=a*rot*r
            pair=np.linalg.lstsq(np.vstack([design.real,design.imag]),np.r_[x.real,x.imag],rcond=None)[0]
            pred=(rot*s)*np.einsum('ij,j->i',b,pair)
            gain=1.-np.linalg.norm(y-pred)**2/np.linalg.norm(y)**2
            errs.append(abs(got[j]-gain))
    assert max(errs)<1.e-10,errs
    return max(errs)

def day_record(args,day,reader=inputs,evaluator=evaluate):
    t,series,src=reader(args.work,day)
    narrow=[item[0] for item in series[1:]]
    source=getscene(args.work,args.root,args.raw,day)
    source['sc'].f.close()
    assert np.array_equal(source['t']-source['t'][0],t)
    scale=source['b']
    meta=read(args.work/'bands'/day/'run.json')['setup']
    rec=tree(args.work,CAP[DAYS.index(day)])
    center=float(rec.findtext('TxRcv/TxWFParameters/FreqCenter'))
    slope=float(rec.findtext('TxRcv/TxWFParameters/LFMRate'))
    width=meta['bandwidth_each_hz']
    assert slope>0 and abs(source['carrier']-center)<1.
    levels=np.stack([np.median(abs(z[:,CENTERS]),axis=0).astype(float) for z in narrow])
    ix=bins(t,.25)
    cut=np.argmin(abs(t[ix[:-1]]-t[-1]*.5))
    windows=[ix[:cut+1],ix[cut:]]
    data={}
    settings=[]
    checks=[]
    probes=np.linspace(0,len(t)-1,5).round().astype(int)
    started=monotonic()
    for b,rf in enumerate(meta['nominal_hz']):
        spec=(rf,width,center,slope)
        table=tabulate(scale,*spec)
        setting=(*spec,table)
        settings.append(setting)
        qa=check_lanes(t[probes],scale[probes],*setting,source['step'],source['width'])
        print(day,b,qa,flush=True)
        checks.append(qa)
        for half,edges in enumerate(windows):
            data[b,half]=compress(t,narrow[b],scale,edges,setting)
            print(day,b,half,len(edges)-1,round(monotonic()-started,1),flush=True)
    err=crosscheck(data,t,narrow,windows,scale,settings,levels)
    native,controls=evaluator(data,levels)
    print(day,'direct',err,'calls',[(o['hz'],o['site'],o['call']) for o in native if o['call']!='none'],flush=True)
    lag=width/slope/scale
    return dict(source=src,controls=controls,measured=native,verification=checks,score_error=err,
              centers_hz=meta['nominal_hz'],slope_hz_per_s=slope,window_hz=width,
              receiver_lane_separation_s=[min(lag),max(lag)],cut_index=ix[cut])


def report(args,reader=inputs):
    table={day:day_record(args,day,reader) for day in DAYS}
    hits={}
    for k in MODES:
        a,b=[set((o['site'],int(o['hz'])) for o in day['measured'] if o['call']==k) for day in table.values()]
        hits[k]=sorted(a&b)
    controls=[row for d in table.values() for row in d['controls']]
    def tally(hz,db):
        out={}
        for kind in KINDS:
            rows=[u for u in controls if u['input']==kind and u['db']==db and (not hz or u['hz']==hz)]
            assert len(rows)==(384 if hz is None else 48)
            out[kind]={mode:sum(u['call']==mode for u in rows) for mode in [*MODES,'none']}
        n=len(rows)
        return dict(n=n,counts=out,valid=bool(out['signed']['signed']>=n*.9 and max(out[k]['signed'] for k in KINDS[1:])<=n*.05))
    totals={db:tally(None,db) for db in (0,20)}
    by_hz={str(hz):{db:tally(hz,db) for db in (0,20)} for hz in F}
    result=dict(plan=filehash(SPEC),inputs=table,hits=hits,modes=MODES,labels=KINDS,totals=totals,frequency=by_hz,
        units='Dimensionless gain, higher is better. The oscillator templates are first order. The added phase controls average the full complex exponential. The constant carrier of a point has a common rotation across bands and does not vary over the aperture.',
        dimensions='Each gain array indexes training lower first, lower last, upper first, upper last. Each predicts the other half in the other band. Then signed, frozen and reverse. Last axis phase versus amplitude. Neighbor and offset arrays have the same mode order.')
    args.out.write_text(json.dumps(result,default=unpack,allow_nan=False,separators=(',',':'))+'\n')
    print(totals)
    print(filehash(args.out))


if __name__=='__main__':
    p=ArgumentParser()
    for name in ['work','root','raw','out']:p.add_argument('--'+name,type=Path,required=True)
    report(p.parse_args())
