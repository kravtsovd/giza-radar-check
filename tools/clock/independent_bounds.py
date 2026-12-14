"""Bound the alias of a pure 648 m sinusoidal response for all shallower trial depths in the port.
No image samples. Source, counterexample and disjoint pulses in independent_plan.json.
"""
import numpy as np
import argparse
from pathlib import Path
import json
from independent_image import theory,CFG,PYRAMID,write,signature


def windows(a,W):
    zeros=np.zeros(a.shape[:-1]+(1,))
    t=np.concatenate((zeros,a.cumsum(axis=-1)),axis=-1)
    return t[...,W:]-t[...,:-W]


class Space:
    def __init__(self,g,s,b):
        e,n,h,other,z=CFG['case_nine_m']
        p=theory.point(g,s,h,0,1)
        np.testing.assert_allclose(p,s['center']+e*s['east']+n*s['north']+h*g['up'],atol=1e-8,rtol=0.)
        v=theory.geometry(g,p,b)['rate']
        self.rate=v
        self.W=W=b['W']
        self.limit=min(300+h,theory.depth(np.pi/np.max(abs(np.diff(v)))))
        self.true=h+z
        self.other=h+other
        self.x=v-np.mean(v)
        th=self.x*theory.path_index(self.true)
        self.c,self.s=np.cos(th),np.sin(th)
        self.scale=np.sqrt(np.maximum(windows(self.x**2,W)-windows(self.x,W)**2/W,0))
        self.yy=windows(self.c**2,W),windows(self.s**2,W),windows(self.c*self.s,W)
        self.penalty=(2*W-1)/(2*W-5)

    def exact(self,idx):
        # X^T P_Y X v = rho^2 X^T X v. Each trial has at most two nonzero roots.
        phi=idx[:,None]*self.x[None,:]
        c,s=np.cos(phi),np.sin(phi)
        W=self.W
        a,b,d=windows(c*c,W),windows(s*s,W),windows(c*s,W)
        det=a*b-d*d
        u,v,w=self.yy
        yy=u*v-w*w
        h=windows(c*self.c,W);i=windows(c*self.s,W)
        j=windows(s*self.c,W);k=windows(s*self.s,W)
        assert np.all(det>1e-9) and np.all(yy>1e-9)
        def product(x,y,z,t):
            return (v*x*z+u*y*t-w*(x*t+y*z))/yy
        m=product(h,i,h,i);n=product(j,k,j,k);o=product(h,i,j,k)
        total=(m*b+n*a-2*d*o)/det
        prod=(h*k-i*j)**2/(yy*det)
        root=.5*(total+np.sqrt(np.maximum(total**2-4*prod,0)))
        small=np.sqrt(2*det/(W+np.sqrt((a-b)**2+4*d*d)))
        assert np.all(np.isfinite(root)) and np.all(root>=-1e-10) and np.all(root<1+1e-8)
        return np.sqrt(np.maximum(root,0)),small

    def bound(self,u,v):
        # Center rate within each window by a rotation. Each row chord is at most its change in angle.
        rho,sig=self.exact(.5*(u+v))
        eps=.5*(v-u)[:,None]*self.scale
        # Deliberate numerical cushions. Bounds are for the continuous real model using the tabulated floating-point rates.
        cap=(rho+1.e-7)*sig+eps
        bot=sig-eps-1.e-9
        q=np.minimum(1.,np.divide(cap,bot,out=np.ones_like(bot),where=bot>0))
        return 1-self.penalty*(1-q.max(axis=1)**2)

    def diagnostic(self):
        window=theory.project(self.rate,self.true,self.other,self.W)
        expected=window['max_window']
        r=theory.path_index(self.other)
        value=float(np.max(self.exact(np.array([r]))[0]**2))
        assert abs(value-expected)<1.e-9
        y=theory.span(self.rate,self.true)
        x=theory.span(self.rate,self.other)
        # A rotation with a common gain has nonnegative determinant. A reflected fit has the opposite sign.
        u=(x[:,0]+1j*x[:,1]).conj()*(y[:,0]+1j*y[:,1])
        v=(x[:,0]+1j*x[:,1])*(y[:,0]+1j*y[:,1])
        pos=abs(windows(u,self.W)/self.W)**2
        neg=abs(windows(v,self.W)/self.W)**2
        # Least squares over real 2x2 coefficients with det>=0. For a reversing fit the optimum is on the rank-one boundary.
        ix=np.arange(len(x)-self.W+1)[:,None]+np.arange(self.W)
        X,Y=x[ix],y[ix]
        Q,R=np.linalg.qr(X)
        B=np.einsum('nki,nkj->nij',Q,Y)
        ok=np.linalg.det(B)*np.linalg.det(R)>=0
        sigma=np.linalg.svd(B,compute_uv=False)
        kept=sigma[:,0]**2+ok*sigma[:,1]**2
        sst=((Y-Y.mean(1,keepdims=True))**2).sum((1,2))
        nonnegative=1-self.penalty*(self.W-kept)/sst
        return dict(K=len(self.x),W=self.W,limit_local_m=self.limit,
                    shallow_for_true_m=theory.partner(self.rate,self.true),
                    match=window,any_phase_r2_upper=1-self.penalty*(1-value),
                    best_same_rotation_circular_energy=float(pos.max()),
                    best_reversed_circular_energy=float(neg.max()),
                    best_det_nonnegative_adjusted=float(nonnegative.max()),
                    det_nonnegative_window_count=int(sum(ok)))


def grid_check(scenes):
    z=np.round(np.arange(.1,315.600001,.5),8)
    out=np.stack([s.bound(theory.path_index(z),theory.path_index(z)) for s in scenes])
    j=int(out.min(axis=0).argmax())
    return dict(n=len(z),positive_all=int(sum(np.all(out>0,axis=0))),strongest_common_upper=float(out[:,j].min()),
                best_local_m=float(z[j]),upper_at_best=out[:,j].tolist())


def continuous(scenes,zlo=.1,zhi=None,ceiling=0.):
    # A common imitator must pass every scene. Different windows and ellipse orientations may be used in each.
    if zhi is None:zhi=min(s.limit for s in scenes)
    u=theory.path_index(np.array([zlo]))
    v=theory.path_index(np.array([zhi]))
    stats=[]
    high=-np.inf
    for lev in range(25):
        if not len(u):break
        cap=[]
        for i in range(0,len(u),384):
            cap.append(np.stack([s.bound(u[i:i+384],v[i:i+384]) for s in scenes]).min(axis=0))
        result=np.concatenate(cap)
        cut=(result<ceiling)
        if np.any(cut):high=max(float(np.max(result[cut])),high)
        stats.append([len(u),int(sum(cut))])
        a,b=u[~cut],v[~cut]
        if len(a)>20000:break
        u=np.r_[a,.5*(a+b)];v=np.r_[.5*(a+b),b]
    return dict(z_from_surface_m=[zlo,zhi],upper_requested=ceiling,cleared=bool(not len(u)),
                upper_verified=high if np.isfinite(high) else None,unresolved_cells=int(len(u)),subdivisions=stats)


def evaluate(folder):
    allscenes={}
    for start in CFG['initial']:
        models=[]
        for day in theory.DAY:
            g=theory.fields(folder,day,start)
            s=theory.site(g,PYRAMID)
            model=Space(g,s,theory.bank(g,s))
            models.append(model)
        allscenes[start]=models
    early,late=allscenes.values()
    return dict(test='https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7679534833',
                independent_inputs='CPHD geometry. No return samples. The 648 m response uses the formula exactly.',
                site_en_h_shallow_deep=CFG['case_nine_m'],
                assumption='Nonzero pure responses with free sine and cosine coefficients on both channels. A noise mixture is outside this calculation.',
                diagnostics={str(k):{day:s.diagnostic() for day,s in zip(theory.DAY,models)} for k,models in allscenes.items()},
                late_grid=grid_check(late),late_continuous=continuous(late,ceiling=-.008),
                all_four_continuous=continuous(early+late,ceiling=-.008))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    write(a.out,evaluate(a.cache))

