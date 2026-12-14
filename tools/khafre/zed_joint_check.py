"""Independent check of zed_joint using the slab integrator of zed_shared_check.
https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7698749106
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, minimize_scalar, linprog
from scipy.ndimage import label
from zed_shared_check import tables,projectors,geometry,convert,integral,MASS,D


def mv(A,t):
    return np.einsum("ij,j->i",A,t)


def design(idx,B):
    a,b=map(lambda t:(46.5+t*3)*D,idx)
    n=np.cos(a)
    e=-np.sin(a)*np.cos(b)
    sd=np.sqrt(B)
    Z=np.array([np.ones(len(a)),n,e,n*n,e*e,n*e]).T
    Q=np.linalg.qr(sd[:,None]*Z)[0]
    P=Q/sd[:,None]
    W=np.vstack([P,-P])
    def dual(y):
        # a feasible dual using all bins. Residual handled by a right inverse of P transpose.
        u=mv(Q.T,y)
        if np.linalg.norm(u)<1e-10:
            return np.linalg.norm(sd*(mv(Q,u)),ord=1)
        lp=linprog(u,A_ub=W,b_ub=np.ones(len(W)),bounds=(None,None),method="highs-ds",
                   options={"primal_feasibility_tolerance":1.e-9,"dual_feasibility_tolerance":1.e-9})
        assert lp.success
        h=np.maximum(-lp.ineqlin.marginals,0.)
        t=h.sum()+np.sum(abs((mv(Q,mv(W.T,h)+u))*sd))
        assert abs(t+lp.fun)<1e-4
        return float(t)
    def fit(v,L):
        z=mv(Q.T,v)
        t=-z
        if L is not None and (mv(W,t)).max()>L:
            # Solve in different orthonormal coordinates. Recheck the original norm by its dual below.
            A=W*100
            sol=minimize(lambda w:np.sum((w+z)**2)/200,np.zeros_like(z),
                         jac=lambda w:(w+z)/100,
                         constraints=[dict(type='ineq',fun=lambda w:L*100-mv(A,w),jac=lambda w:-A)],
                         method="SLSQP",options={"ftol":1.e-13,"maxiter":500})
            t=sol.x
            t*=min(1.,L/(mv(W,t)).max())
        y=v+mv(Q,t)
        w=dual(y)
        gap=2*(y@(mv(Q,t))+(L or 0.)*w)
        assert -1.e-6<=gap<.0005,gap
        assert L is not None or w<1.e-6
        return y,float(y@y),float(min(mv(P,t))),float(max(mv(P,t))),float(gap)
    return fit,dual


def restrict(cost,mode):
    stack=cost.reshape(100,5,8)
    if mode=="floor":
        # Price every unit of air. Per story, pick the cheapest seven slices and any beneficial cells therein.
        def support(price):
            chunks=np.minimum(0.,stack-price).sum(axis=0)
            return float(2800*price+np.sort(chunks,axis=1)[:,:7].sum())
        opt=minimize_scalar(lambda t:-support(t),bounds=(cost.min(),cost.max()),method='bounded',
                             options={'xatol':1e-13})
        return support(opt.x)
    if mode=="equal":
        return float(np.sort(stack.transpose(1,0,2).reshape(5,800),axis=-1)[:,:560].sum())
    return float(math.fsum(np.partition(cost,2799)[:2800]))


def mask(x,mode):
    cols=np.arange(4000)
    y=np.zeros(4000)
    story=cols%40//8
    if mode=="floor":
        vals=x.reshape(100,5,8)
        levels=np.argmin(np.sum(vals**2,axis=0),axis=1)+np.arange(5)*8
        cols=cols[~np.isin(cols%40,levels)]
    for j in range(5 if mode=="equal" else 1):
        c=cols[story==j] if mode=="equal" else cols
        n=560 if mode=="equal" else 2800
        y[c[np.argsort(-x[c],kind="stable")[:n]]]=1.
    assert y.sum()==2800
    if mode=="floor":
        assert np.all(y.reshape(100,5,8).sum(axis=0).min(axis=1)==0)
    return y


def verify(raw,s,joint,tab,d,divisions,transfer=None):
    A,rays,den,fwd,rev=geometry(s,raw,tab)
    idx,B,counts,proj=d
    fit,dual=design(idx,B)
    i,j,L,cap,f0,wt,extra,u=rays
    i,j=i.astype(int),j.astype(int)
    scale=np.sqrt(B)/den[idx]
    rock,iron,curves=tab
    def change(x,where=slice(None)):
        E=convert(100*raw["rho"]*(L[where,None]-cap[where,None]*x)/u[where,None]+extra[where,None],
                  rock[::-1])+MASS
        return integral(E,np.broadcast_to(u[where,None],E.shape),curves)/f0[where,None]-1.
    def predict(x):
        mat=np.zeros((30*raw["q"],30*raw["q"]))
        np.add.at(mat,(i,j),wt*change((A@x)[:,None]).ravel())
        return scale*fwd(mat)[idx]
    if transfer is not None:
        transfer(predict,fit)
    cert={}
    report={}
    for name,v in joint['trials'].items():
        limit=v["fit_cap"]
        mode=v['allocation']
        x=np.asarray(v['voxel_fractions'])
        bmask=mask(x,mode)
        Y=np.asarray(v["y"])
        nully,baseline,_,_,_=fit(-counts,limit)
        pred=predict(bmask)
        y,val,lo,hi,gap=fit(pred-counts,limit)
        np.testing.assert_allclose(val-baseline,v['example']['delta'][str(limit)],atol=1e-6,rtol=0)
        z=np.linalg.norm(fit(predict(x)-counts,limit)[0]-Y)
        assert z<3.e-5,z
        y0=Y if limit is not None else proj("quad",Y)
        size=dual(y0)
        probe=np.zeros((30,30))
        probe[idx]=2*scale*y0
        c=rev(probe)[i,j]*wt
        degree=A @ x
        left=np.maximum(0.,degree-1./16)
        right=np.minimum(1.,degree+1./16)
        vals=change(np.column_stack([left,right,np.ones(len(left))]))
        m=c*np.where(c>=0,(vals[:,1]-vals[:,0])/(right-left),vals[:,2])
        cert[name]=dict(c=c,m=m,y=y0,mode=mode,limit=limit,terms=[],norm=size)
        components=label(bmask.reshape(10,10,40))[0].ravel()
        report[name]=dict(binary_delta=val-baseline,baseline=baseline,min_correction=lo,max_correction=hi,
                dual_gap=gap,components=sorted(np.bincount(components)[1:].tolist(),reverse=True),
                dual_residual_difference=z,dual_size=size,
                actual_extra=float(pred@np.sqrt(B)),initial_dual_size=v["dual_norm_bound"])
    knots=np.linspace(0,1,divisions+1)[None,:]
    for k in range(0,len(i),540):
        w=slice(k,k+540)
        F=change(knots,w)
        assert np.min(np.diff(F,axis=1))>=-1.e-12
        for part in cert.values():
            c=part['c'][w,None]
            m=part['m'][w,None]
            lo=c*np.where(c>=0,F[:,:-1],F[:,1:])
            hi=m*np.where(m>=0,knots[:,1:],knots[:,:-1])
            part["terms"].append(math.fsum((lo-hi).min(axis=1)))
    for key,v in cert.items():
        y=v["y"]
        cost=restrict(A.T@v["m"],v["mode"])
        pay=2*(v["limit"] or 0.)*v["norm"]
        bound=math.fsum(v["terms"])+cost-2*y@counts-pay
        ref=report[key]
        lower=max(bound,0)**2/(4*(y@y))-ref["baseline"]
        assert lower<ref["binary_delta"]+1.e-7
        ref.update(cell_bound=cost,second_lower=lower,first_lower=joint["bounds"][key]["lower"])
        print(s["site"],key,round(lower,3),round(ref["binary_delta"],3),flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ["result","csv","tables","out"]:
        p.add_argument("--"+arg,required=True,type=Path)
    p.add_argument("--intervals",type=int,default=256)
    a=p.parse_args()
    data=json.loads(a.result.read_text())
    path=a.result.parent/data['witness_file']
    assert path.parent==a.result.parent and path.name.startswith('share178')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==data['witness_digest']
    raw=json.loads(path.read_bytes())
    assert hashlib.sha256(a.csv.read_bytes()).hexdigest()==raw['input_sha256'][a.csv.name]
    tab=tables(a.tables,raw["input_sha256"])
    d=projectors(a.csv)
    out=dict(plan=data['plan'],joint_sha256=hashlib.sha256(a.result.read_bytes()).hexdigest(),
             check="Different slab and angular integration, constrained least squares with a linear program for the dual bound, a global price for the layer constraint, monotone secant supports. Original spatial and angular grid. No inference beyond this finite model.",intervals=a.intervals,scores={})
    for k,entry in data['sites'].items():
        out['scores'][k]=verify(raw,raw['scores'][k],entry,tab,d,a.intervals)
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
