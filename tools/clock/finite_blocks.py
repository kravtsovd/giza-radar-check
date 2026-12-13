"""Predict displacement between frequency windows with a finite-pulse response.
https://github.com/kravtsovd/giza-radar-check/issues/7#issuecomment-7669386734
Run finite.py and geographic_score.py first. The historical data and results stay unchanged.
"""
from scipy.interpolate import CubicSpline
from scipy.linalg.blas import dgemm
from chirp import bins,judge,native_detail
from finite import (Pulse,cache,save,read,np,json,unpack,ROOT,SPEC,Path,ArgumentParser,monotonic,
    MOTION,K,F,OFS,ALL,OFF,ORD,HALF,Z,CENTERS,PLAN,DAYS,MODES,KINDS,INJECT_PHASE,
    METHODS,filehash,get_series)
M=len(ALL)
L=len(F)
N=264
NC=len(CENTERS)
NS=NC*4*L
S=len(OFF)
DEG=4
FRACTIONS=(.1,1.,10.)


def coeff(y):
    # Column order: frequency, site, candidate law, phase or amplitude, node, projection axis.
    n=len(y)
    x=y[:,:2*HALF].reshape(n,2,M,2).transpose(2,1,0,3)
    fixed=np.empty_like(x)
    fixed[:,0]=y[:,2*HALF,None]
    fixed[:,1]=K
    return x,fixed


def carrier_design(y,delta,fc,sel=slice(None)):
    x,d=coeff(y)
    d[:,1]*=fc
    m=np.stack([x[sel],d[sel],x[sel].conj()],axis=1)
    m[:, :, 0]*=1j
    w=np.exp((Z*ALL[sel,None,None])*delta.T)
    plus=m[:,None,:,:,:,0]*w[:,:,None,None,:]
    minus=m[:,None,:,:,:,1]*w.conj()[:,:,None,None,:]
    out=np.stack([.5*(plus+minus),.5j*(plus-minus)],axis=-1)
    return out


def ctrl(y,instant,fc):
    # Use the entire nonlinear sum for the controls. The varying amplitude input is linear in a pure sine.
    t=np.exp(Z*(instant[:,:,None]*F)+1j*INJECT_PHASE)
    co=y[:,2*HALF+1:].reshape(len(y),2,L,len(ORD))
    flat,pulse=co[:,0],co[:,1]
    z=np.zeros((len(y),L,4,NC),complex)
    w=np.ones_like(t)
    a=t.transpose(0,2,1)
    for k in range(7):
        for n in ((0,) if k==0 else (k,-k)):
            v=(w if n>=0 else w.conj()).transpose(0,2,1)
            u=pulse[:,:,6+n,None]
            z[:,:,0]+=u*v
            z[:,:,1]+=flat[:,:,6+n,None]*v
            z[:,:,2]+=u.conj()*v
        w*=t
    am=y[:,HALF:2*HALF].reshape(len(y),M,2)[:,::S]
    z[:,:,3]=1+(.5*MOTION/1j)*(am[:,:,0,None]*a-am[:,:,1,None]*a.conj())
    return z.reshape(len(y),NS)


def nodes(t):
    # Interpolate only RF integrals and slow geometric corrections. The oscillation uses every actual time.
    c=(t-t[0])*(2/(t[-1]-t[0]))-1
    targets=np.cos(np.arange(DEG+1)*np.pi/DEG)
    ii=np.argmin(abs(c[:,None]-targets),axis=0)
    basis=np.polynomial.chebyshev.chebvander(c,DEG)
    interp=np.linalg.solve(basis[ii].T,basis.T).T
    assert np.max(abs(interp.sum(axis=1)-1))<1.e-12 and np.max(abs(interp))<2.
    return ii,interp


def core_block(m,t,interp,y):
    ph=np.exp((Z*t[:,None])*m)
    U=np.empty((len(t),len(m),len(interp[0]),2))
    U[:,:,:,0]=ph.real[:,:,None]*interp[:,None]
    U[:,:,:,1]=ph.imag[:,:,None]*interp[:,None]
    U=U.reshape(len(t),len(m),-1)
    U-=U.mean(axis=0)
    V=np.ascontiguousarray(y).view(np.float64)
    W=dgemm(1.,U.reshape(len(t),-1).T,V)
    q=W.copy(order='C').view(np.complex128).reshape(len(m),U.shape[2],-1)
    g=np.einsum('nfi,nfj->fij',U,U)
    return q,g


def turn(x):
    return np.stack([-x[...,1],x[...,0]],axis=-1)


def qapply(axis,mom):
    return np.einsum('fnahp,fnp->fnah',axis,mom)


def reduce_block(nodes_design,q,g):
    # apply the same nuisance projection to the complex four-dimensional signal and each two-coefficient real fit.
    a=nodes_design.reshape(M,N,3,2,-1)
    b=turn(nodes_design).reshape(M,N,3,2,-1)
    realgram=np.empty((M,N,3,2,2,2))
    q0=np.empty((M,N,3,2,2),complex)
    q1=np.empty((M,NC,3,2,2,4),complex)
    cross=q[:,:,N:].reshape(L,S,g.shape[-1],L,4,NC)
    cross=cross[np.arange(L),:,:,np.arange(L),:,:].reshape(M,g.shape[-1],4,NC).transpose(0,3,1,2)
    for k,axis in enumerate((a,b)):
        aux=np.einsum('fnahp,fpq->fnahq',axis,g)
        realgram[...,k,k]=np.einsum('fnahp,fnahp->fnah',axis.conj(),aux).real
        if k==0:
            realgram[...,1,0]=realgram[...,0,1]=np.einsum('fnahp,fnahp->fnah',b.conj(),aux).real
        q0[...,k]=qapply(axis.conj(),q[:,:,:N].transpose(0,2,1))
        q1[...,k,:]=np.einsum('fnahp,fnpk->fnahk',axis[:,CENTERS].conj(),cross)
    return realgram,q0,q1


def summarize(p,table,z,edges,lane,method):
    spline=CubicSpline(p.grid,table,axis=0,extrapolate=False)
    gr=np.zeros((M,N,3,2,2,2))
    cr=np.zeros((M,N,3,2,2),complex)
    cp=np.zeros((M,NC,3,2,2,4),complex)
    avg=np.zeros(N+NS,complex)
    energy=np.zeros(N+NS)
    order=np.tile(CENTERS,L*4)
    mutual=np.zeros(NS,complex)
    err=clockerr=0.
    dtmin=np.full(N,np.inf)
    dtmax=-dtmin
    tic=monotonic()
    for j,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
        n=hi-lo
        t=p.t[lo:hi]
        y=spline(p.scale[lo:hi])
        offsets=p.clock(slice(lo,hi))
        dtmin=np.minimum(dtmin,offsets.min(axis=0))
        dtmax=np.maximum(dtmax,offsets.max(axis=0))
        instant=t[:,None]+offsets[:,CENTERS]
        u=ctrl(y,instant,p.fc)
        r=np.empty((n,N+NS),complex)
        r[:,:N]=z[lo:hi]
        r[:,N:]=u
        avg+=r.sum(axis=0)
        r-=r.mean(axis=0)
        energy+=np.einsum('ni,ni->i',r,r.conj()).real
        mutual+=np.einsum('ni,ni->i',r[:,order].conj(),r[:,N:])
        ii,poly=nodes(t)
        q,g=core_block(ALL,t,poly,r)
        D=carrier_design(y[ii],offsets[ii],p.fc)
        clockerr=max(clockerr,abs(offsets-np.einsum('nk,kp->np',poly,offsets[ii])).max())
        check=np.unique(np.r_[n//7,n//3,n//2,2*n//3,6*n//7])
        loc=np.unique(np.r_[CENTERS,(j*5+np.arange(7))%N])
        for k in check:
            near=np.einsum('fnahlr,l->fnahr',D[:,loc],poly[k])
            exact=carrier_design(y[k:k+1],offsets[k:k+1,loc],p.fc)
            err=max(err,abs(near-exact[...,0,:]).max())
        assert err<5.e-7 and clockerr<2.e-12,(err,clockerr)
        G,Q,V=reduce_block(D,q,g)
        gr+=G
        cr+=Q
        cp+=V
        if j==0 or (j+1)%15==0 or j+2==len(edges):
            print(p.day,lane,method,'blocks',j+1,len(edges)-1,'elapsed',round(monotonic()-tic,1),
                 'check',round(err,13),flush=True)
    assert np.min(energy)>0 and np.isfinite(cp).all()
    record=dict(lo=edges[0],hi=edges[-1],dmin=dtmin,dmax=dtmax,design_error=err,clock_error=clockerr)
    return dict(g=gr,q=cr,controls=cp,mean=avg/(edges[-1]-edges[0]),energy=energy,mutual=mutual),record

def sources(args,day):
    p=Pulse(args,day)
    t,series,source=get_series(args.work,day,'vacuum',{})
    assert np.array_equal(p.t,t)
    entry=read(args.work/'finite_pulse.json')
    assert entry['program']==filehash(ROOT/'finite.py') and entry['plan']==filehash(SPEC)
    sample=cache(args.work,day)
    assert filehash(sample)==entry['records'][day]['cache_digest']
    fields=np.load(sample,mmap_mode='r',allow_pickle=False)
    ix=bins(t,.25)
    cut=np.argmin(abs(t[ix[:-1]]-t[-1]*.5))
    windows=[ix[:cut+1],ix[cut:]]
    reference=read(args.work/'geo_vacuum.json')['inputs'][day]
    assert source==reference['source'] and int(ix[cut])==reference['cut_index']
    z=[v[0] for v in series[1:]]
    levels=np.stack([np.median(abs(a[:,CENTERS]),axis=0).astype(float) for a in z])
    return p,source,z,fields,windows,levels


def calc(args):
    for day in DAYS:
        p,source,z,fields,windows,levels=sources(args,day)
        folder=args.work/'finite_blocks'
        folder.mkdir(exist_ok=True)
        proof=dict(program=filehash(Path(__file__)),inputs=filehash(args.work/'finite_pulse.json'),record=source,
               date=day,method=METHODS,degree=DEG,control_gain_median=levels,checks={})
        for op,method in enumerate(METHODS):
            for lane in range(2):
                for half,edges in enumerate(windows):
                    name=f'{day}_{method}_{lane}_{half}'
                    dest=folder/(name+'.npz')
                    sums,check=summarize(p,fields[lane,op],z[lane],edges,lane,(method,half))
                    np.savez(dest,**sums)
                    proof['checks'][name]=dict(**check,sha256=filehash(dest))
        save(folder/(day+'.json'),proof)


if __name__=='__main__':
    parser=ArgumentParser()
    for key in ['work','raw','root']:parser.add_argument('--'+key,type=Path,required=True)
    calc(parser.parse_args())

