"""Can the drawing constrain depth under a common camera?

Compare perspective and parallel models with and without the circle overlays.
No impact on the inference from radar observables. See camera_plan.json.
"""
# solve at fixed depth and error; with positive denominators these inequalities are linear.
from termini_rescue import *
from termini import BASE
from time import monotonic
CAM=locked('camera_plan')
ASC=137.
SUMMIT=np.array([700.,92.])

def world(uv,z):
    return np.column_stack([uv,np.full(len(uv),z),np.ones(len(uv))])

def mapto(m,w):
    homog=np.einsum('ij,nj->ni',m,w)
    if np.any(homog[:,2]<=.024):raise ValueError('Camera through image')
    return homog[:,:2]/homog[:,2,None]

def lines(x,normals,cap):
    v=np.concatenate([normals,-cap[:,:,None]],axis=2)
    return np.einsum('nmp,nq->nmpq',v,x).reshape(-1,12)

class Check:
    def __init__(self,depth,g=None,order=None,parallel=False,n=32):
        self.d=depth
        self.g=g
        self.order=order
        self.parallel=parallel
        self.n=n
        ang=np.arange(n)*2*np.pi/n
        axes=np.column_stack([np.cos(ang),np.sin(ang)])
        w=np.vstack([world(U,0),world(U,1),world([[.5,.5]],-ASC/depth)])
        self.w=w
        self.ref=np.vstack([BASE,DEEP,SUMMIT])
        vectors=np.broadcast_to(axes,(len(w),n,2))
        support=np.einsum('ik,jk->ij',self.ref,axes)
        self.base=lines(w,vectors,support)
        self.grad=lines(w,np.zeros_like(vectors),np.ones_like(support))
        z=np.zeros((len(w),12))
        z[:,8:]=w
        self.e=z[4:8].mean(0,keepdims=True)
        self.f=np.ones(1)
        if parallel:
            self.e=np.eye(12)[8:]
            self.f=np.r_[np.zeros(3),1.]
        self.tail=[-z,z]
        self.b=np.r_[np.zeros(len(self.base)),-np.full(len(w),.025),np.full(len(w),5.)]
        if order is not None:
            self.x=world(project(fit(U,U[g]),Q),1.)
            phi=EL[order,4]
            r=np.array([[np.cos(phi),np.sin(phi)],[-np.sin(phi),np.cos(phi)]]).transpose(2,0,1)
            r=r/EL[order,2:4,None]
            normal=np.einsum('ki,mij->mkj',axes,r)
            mapped=np.einsum('mki,ij->mkj',normal,INV[:2,:2])
            offset=np.einsum('mki,mi->mk',normal,EL[order,:2]-INV[:2,2])
            self.ell=lines(self.x,mapped,offset)
            self.delta=lines(self.x,np.zeros_like(mapped),np.ones_like(offset))
            self.b=np.r_[self.b,np.zeros(len(self.ell))]

    def solve(self,limit,inner=True):
        fac=np.cos(np.pi/self.n) if inner else 1.
        A=[self.base+(limit*fac)*self.grad,*self.tail]
        if self.order is not None:A.append(self.ell+fac*self.delta)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options detected.*')
            z=np.vstack(A)
            slack=np.full(len(z),-1.)
            slack[len(self.base):len(self.base)+18]=0.
            r=linprog(np.r_[np.zeros(12),1.],np.column_stack([z,slack]),self.b,
                      np.column_stack([self.e,np.zeros(len(self.f))]),self.f,bounds=(None,None),method='highs-ds',
                      options=dict(threads=1,primal_feasibility_tolerance=1.e-8))
        if not r.success:raise RuntimeError(r.message)
        if r.x[12]>1.e-9:return None
        m=r.x[:12].reshape(3,4)
        p=mapto(m,self.w)
        err=np.linalg.norm(p-self.ref,axis=1)
        assert err.max()<=limit*(1 if inner else 1/np.cos(np.pi/self.n))+2.e-6
        assert np.linalg.matrix_rank(m)==3
        metric=m*np.array([1/SIDE,1/SIDE,1/self.d,1.])
        info=dict(camera_normalized=m,camera_metres_down=metric,depth_m=self.d,parallel=self.parallel,
                 limit_px=limit,inner=inner,projected_px=p,vertex_residuals_px=err,
                 rms_px=np.mean(err**2)**.5,maximum_px=err.max(),sample_denominators=self.w@m[2])
        if self.order is not None:
            pred=mapto(m,self.x)
            dist=ellipse_norm(inverse(T,pred),EL)[ROWS,self.order]
            assert dist.max()<= (1 if inner else 1/np.cos(np.pi/self.n))+1.e-7
            info.update(radii=dist,order_1_to_8=self.order+1,symmetry=self.g,prediction_px=pred)
        return info

def limits(test,cutoff):
    def optimize(inner,lo,hi):
        val=test.solve(hi,inner)
        if val is None:return hi,None
        while (hi-lo)>.08:
            mid=(lo+hi)/2
            cur=test.solve(mid,inner)
            if cur is None:lo=mid
            else:hi=mid;val=cur
        return lo,val
    lo,hit=optimize(False,0.,cutoff)
    if hit is None:return lo,None
    return lo,optimize(True,lo,cutoff)[1]

def model(d,orders,kind):
    # The lower-only screening contains every allowed positive-denominator
    # camera at the same corner tolerance and in the listed order family.
    cutoff=130. if kind=='inside' else 220.
    checks=[Check(d,g,o,n=32) for g,o in orders] if kind=='inside' else [Check(d,parallel=kind=='parallel')]
    best=None
    results=[]
    for test in checks:
        lo,w=limits(test,cutoff)
        results.append(lo)
        if w is not None and (best is None or w['maximum_px']<best['maximum_px']):
            best=w
            cutoff=w['maximum_px']+.01
    return dict(lower_bound=min(results),upper_bound=None if best is None else best['maximum_px'],camera=best)

def main():
    t=monotonic()
    eligible=[(g,o) for g in SYMS for o in trial_orders() if solve(g,o,130,1.,16,False)]
    results={}
    for d in CAM['depths_m']:
        rows={k:model(d,eligible,k) for k in ['perspective','parallel','inside']}
        results[str(d)]=rows
        print(d,*[(round(v['lower_bound'],2),round(v['upper_bound'],2) if v['camera'] else '-') for v in rows.values()],flush=True)
    print('seconds',round(monotonic()-t,2))
    return dict(plan=digest(HERE/'camera_plan.json'),code=digest(Path(__file__)),
        source=digest(HERE/'termini_transfer.json'),ellipse_model=digest(HERE/'termini_rescue.py'),
        lower_orientation_filters=eligible,
        method='A 3 x 4 matrix maps east-like, north-like and down coordinates in the drawing to image points by homogeneous division. Axes use the lower square orientation, not a signed geodetic frame. The average denominator over lower corners is one. Bound corner and apex denominators to [0.025,5]. Each convex screen-error disk becomes 32 linear inequalities. The outer polygon relaxes the bound and the inner polygon guarantees an example. Bound gaps also include 0.08 pixel search resolution. Upper bounds and all reported examples use actual Euclidean error checks.',
        constraints='Use the separately locked vertex assignments and 137 m summit. Parallel fixes the denominator to one. Inside requires perspective, an original ellipse interior for each green plan mark and one of four orders under every axis choice. The ellipse restriction uses the published texture fit, not a new translation. Positive depth is downward from the depicted horizontal base. This is metrology of a graphic, not a satellite camera fit.',
        results=results)

if __name__=='__main__':save(HERE/'camera_results.json',main())
