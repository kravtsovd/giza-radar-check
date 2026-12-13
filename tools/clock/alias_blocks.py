"""How much of one specified frequency fold remains after fitting two reduced RF bands?
https://github.com/kravtsovd/giza-radar-check/issues/7#issuecomment-7669724179
Clock and response geometry only. A competitor is allowed to change each block.
See https://patents.google.com/patent/US5565872A/en and finite.py for the pulse limitations.
"""
import numpy as np
from chirp import (F,PLAN,DAYS,CENTERS,K)
from finite import Z,Pulse,read,filehash,ROOT,save,Path,ArgumentParser
from motion_io import bins

PLANFILE=ROOT/'alternatives_plan.json'
assert filehash(PLANFILE)=='9d867b70f4f50e79dca5f44b643eddd2918c7949d5b4c2ff92454fd96ef19c04'
TYPES=['affine_frozen','actual_frozen','affine_sweep','actual_sweep']
LABELS=('common','independent')
PULSE_REG=ROOT/'finite-plan.json'


def sinc_hann(u):
    # integrate a continuous normalized Hann window, returning both its value and its derivative.
    assert abs(u).max()<.25
    v=np.sinc(u)
    b=1-u*u
    t=np.divide(np.cos(np.pi*u)-v,u,out=np.zeros_like(u),where=(abs(u)>1.e-4))
    t=np.where(abs(u)>1.e-4,t,-np.pi**2*u/3+np.pi**4*u**3/30-np.pi**6*u**5/840)
    return v/b,t/b+2*u*v/(b*b)


def model(p,scale,freq):
    # time, site, test frequency, lane
    width=p.width/scale[:,None,None]
    middle=p.rf[None,None,None,:]/scale[:,None,None,None]
    z=width*freq[None,:,:]/p.slope
    a,b=sinc_hann(z)
    u=np.exp((Z/p.slope)*(middle-p.fc)*freq[None,:,:,None])
    return K*u*(middle*a[...,None]+(width/Z*b)[...,None])


def weighted(p,scale,freq):
    a=model(p,scale,freq)
    exact=np.zeros_like(a)
    x,w=np.polynomial.legendre.leggauss(24)
    w=w*(1+np.cos(np.pi*x))/2
    for xx,v in zip(x,w):
        rf=(p.rf+xx*p.width/2)/scale[:,None]
        exact+=v*(K*rf[:,None,None,:])*np.exp((Z/p.slope)*freq[None,:,:,None]*(rf-p.fc)[:,None,None,:])
    d=float(abs(a-exact).max())
    assert d<5.e-13
    return d


def gram(a,b):
    out=np.empty(a.shape[1:]+(2,2))
    out[...,0,0]=np.einsum('n...,n...->...',a.real,b.real)
    out[...,0,1]=np.einsum('n...,n...->...',a.real,b.imag)
    out[...,1,0]=np.einsum('n...,n...->...',a.imag,b.real)
    out[...,1,1]=np.einsum('n...,n...->...',a.imag,b.imag)
    return out


def root(g):
    eig,b=np.linalg.eigh(g)
    assert (eig[...,1]>0).all()
    keep=eig>eig[...,1:]*1.e-12
    scale=1/np.sqrt(np.where(keep,eig,1.))
    return b*(scale*keep)[...,None,:],np.sum(keep,axis=-1)


def residual(x,y):
    X=x-x.mean(axis=0)
    Y=y-y.mean(axis=0)
    c=gram(X,Y)
    v,n=root(gram(Y,Y))
    a,r=root(gram(X,X).sum(axis=-3))
    u,m=root(gram(Y,Y).sum(axis=-3))
    assert np.min(r)==2
    # Combined responses share one real coefficient pair. In the wider family each channel may choose its own pair.
    shared=np.einsum('...ij,...ik,...kl->...jl',a,c.sum(axis=-3),u)
    by_channel=np.einsum('...ij,...hik,...hkl->...hjl',a,c,v)
    powers=np.stack((np.einsum('...ik,...jk->...ij',shared,shared),
                     np.einsum('...hik,...hjk->...ij',by_channel,by_channel)),axis=-3)
    left=1.-np.linalg.eigvalsh(powers)[...,::-1]
    assert np.max(left)<=1.+1.e-10 and np.min(left)>-1.e-8
    assert np.min(left[...,0,:]-left[...,1,:])>-1.e-8
    return np.clip(left,0,1),int(min(n.min(),m.min()))


def explicit(x,y,i,j):
    X=x[:,i,j]-x[:,i,j].mean(axis=0)
    Y=y[:,i,j]-y[:,i,j].mean(axis=0)
    def pair(z):
        return np.column_stack([z.real.ravel(),z.imag.ravel()])
    q=np.linalg.qr(pair(X))[0]
    both=pair(Y)
    on_own=np.column_stack([pair(Y*np.array([1.,0.])),pair(Y*np.array([0.,1.]))])
    raw=[]
    for b in (both,on_own):
        proj=q-np.einsum('ni,ij->nj',b,np.linalg.lstsq(b,q,rcond=1.e-6)[0])
        raw.append(np.linalg.svd(proj,compute_uv=False)[::-1]**2)
    return np.stack(raw)


def analyze(p):
    ix=bins(p.t,.25)
    values=[]
    dt=[]
    family=np.broadcast_to(F,(len(CENTERS),len(F)))
    validation=[]
    for k,(a,b) in enumerate(zip(ix[:-1],ix[1:])):
        t=p.t[a:b,None]+p.clock(slice(a,b))[:,CENTERS]
        seq=p.rows[a:b]-p.rows[a]
        n=seq-seq.mean()
        slope=np.einsum('i,ij->j',n,t)/np.sum(n*n)
        assert np.min(slope)>0
        rt=t-t.mean(axis=0)
        line=n[:,None]*slope
        fold=np.rint(family*slope[:,None])
        alias=family-fold/slope[:,None]
        scale=p.scale[a:b]
        fast=model(p,scale,F[None,:])
        slow=model(p,scale,alias)
        frozen=(K*p.rf[None,None,None,:]/scale[:,None,None,None])
        mode=[]
        ranks=[]
        for u,v in ((frozen,frozen),(fast,slow)):
            for clock in (line,rt):
                x=u*np.exp(Z*clock[:,:,None,None]*F[None,None,:,None])
                y=v*np.exp(Z*clock[:,:,None,None]*alias[None,:,:,None])
                out,rank=residual(x,y)
                mode.append(out)
                ranks.append(rank)
                if k in (0,(len(ix)-1)//2,len(ix)-2):
                    for i,j in [(0,0),(7,7),(3,2)]:
                        exp=explicit(x,y,i,j)
                        validation.append(abs(exp-out[i,j]).max())
        table=np.stack(mode)
        assert table[0].max()<1.e-8
        values.append(table)
        dt.append(dict(first=int(a),stop=int(b),rows=[int(p.rows[a]),int(p.rows[b-1])],
                 local_hz=1/slope,orders=fold.astype(int),alias_hz=alias,
                 min_fit_rank=ranks,maximum_clock_residual_s=np.max(abs(rt-line),axis=0)))
        if k%32==0:print(p.day,k,b,flush=True)
    all=np.stack(values)
    assert max(validation)<2.e-8
    digest={}
    for a,kind in enumerate(TYPES):
        digest[kind]={}
        for i,label in enumerate(LABELS):
            v=all[:,a,:,:,i,:]
            digest[kind][label]=dict(overall=np.percentile(v[...,0],[0,10,25,50,75,90,100]),
                by_hz=np.percentile(v[...,0],[0,10,50,90,100],axis=(0,1)),ceiling_median=np.median(v[...,1],axis=(0,1)),
                below_one_percent=np.sum(v[...,0]<.01,axis=(0,1)))
    probes=weighted(p,p.scale[::5611],np.vstack([F,np.array(dt[0]['alias_hz'])]))
    return dict(raw=p.original['note']['input'],frequency=F,source=PLAN['sites'],clock=dt,
         count=len(ix)-1,tests=all.shape[0]*all.shape[2]*all.shape[3],axis=list(all.shape),
         scores=all,summary=digest,direct_max_error=max(validation),integral_max_error=probes)


def run(args):
    out=dict(plan=filehash(PLANFILE),code=filehash(Path(__file__)),pulse=filehash(PULSE_REG),
       order='Unexplained fractions by block, clock and sweep model, site, frequency, calibration, then minimum and maximum over phase.',
       models=TYPES,calibration=LABELS,overall_percentiles=[0,10,25,50,75,90,100],
       by_hz_percentiles=[0,10,50,90,100],dates={})
    for d in DAYS:
        out['dates'][d]=analyze(Pulse(args,d))
    save(args.work/'alias_blocks.json',out)


if __name__=='__main__':
    parser=ArgumentParser()
    for key in ['work','raw','root']:parser.add_argument('--'+key,type=Path,required=True)
    run(parser.parse_args())

