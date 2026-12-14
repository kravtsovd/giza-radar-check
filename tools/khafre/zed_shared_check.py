"""Independent check of the proposed finite-grid Khafre bound.
https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7698425335
This verifier reads the candidate voxel fractions and dual vector.
It derives different ray slopes, intersects slabs, and recomputes the muon law
and angular kernel without importing any code from the original implementation.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from itertools import product

import numpy as np
from scipy.special import erf
from scipy.ndimage import label
from scipy.sparse import coo_matrix

MASS = 0.10565839
D = np.pi/180


def tables(path, source):
    # cumulative flux integrates each published bin. Its representative momentum is not a bin edge.
    def get(name):
        inp = path/name
        assert hashlib.sha256(inp.read_bytes()).hexdigest()==source[name]
        return inp.read_text().splitlines()
    def stop(name):
        rows=[]
        for line in get(name):
            values=line.split()
            try:
                kinetic, length = float(values[0])/1000, float(values[8])
            except (ValueError, IndexError):
                continue
            if kinetic>.01:
                rows.append((kinetic,length))
        out=np.array(rows)
        assert (np.diff(out,axis=0)>0).all()
        return out.T
    rock,iron=(stop("muE_"+s+".txt") for s in ("calcium_carbonate","iron_Fe"))
    groups={}
    for n in ("l3c_tables.csv","l3c_extra.csv"):
        for r in csv.DictReader(get(n)):
            c=float(r["cos_low"])
            a,b,x,v=[float(r[k]) for k in ("p_low_gev_c","p_high_gev_c","p_representative_gev_c","flux_times_p_cubed")]
            groups.setdefault(c,[]).append((a,b,(b-a)*v/x**3))
    curves=[]
    for lo,entries in sorted(groups.items()):
        a,b,f=np.asarray(sorted(entries)).T
        assert (a[1:]==b[:-1]).all() and np.min(f)>0
        disp=np.append(a,b[-1])[::-1]
        curves.append((lo,1./disp**2,np.r_[0.,np.cumsum(f[::-1])]))
    assert sum(len(v[1])-1 for v in curves)==98
    return rock,iron,curves


def projectors(src,full=False):
    rows=[]
    for v in csv.DictReader(src.read_text().splitlines()):
        i,j=int(v['row']),int(v['col'])
        a,b=D*(46.5+3*np.array([i,j]))
        if (int(v["predicted"])>30 if full else np.sin(a)*np.sin(b)>=np.cos(35*D)):
            rows.append((i,j,int(v['observed']),int(v['predicted']),-np.sin(a)*np.cos(b),np.cos(a)))
    ii,jj,obs,bg,e,n=np.array(rows).T
    assert (len(rows),sum(obs),sum(bg))==((750,648332,647456) if full else (432,552849,552794))
    X = np.stack((np.ones(len(n)),n,e,e**2,n*e,n**2),axis=1)*np.sqrt(bg[:,None])
    def project(k,h):
        A=X[:,:2] if k=='north' else X
        return h-np.einsum("ij,j->i",A,np.linalg.lstsq(A,h,rcond=None)[0])
    return (ii.astype(int),jj.astype(int)),bg,(obs-bg)/np.sqrt(bg),project


def angular(q):
    v=45+(np.arange(q*30)+.5)*(3/q)
    r=np.sin(D*v)
    u=np.outer(r,r)
    e,n=-np.outer(r,np.cos(D*v))/u,np.cos(D*v)[:,None]/u
    edges=(45+3*np.arange(31))[None,:]-v[:,None]
    def norm(a):
        return .5*np.diff(erf(a/(2*np.sqrt(2))),axis=-1)
    p=norm(edges)
    b=norm(edges[None,:,:]*r[:,None,None])
    def spread(x):
        tmp=np.einsum("abc,ab->ac",b,x)
        return np.einsum("ai,aj->ij",p,tmp)
    def back(x):
        tmp=np.einsum("ai,ij->aj",p,x)
        return np.einsum("ac,abc->ab",tmp,b)
    return u,e,n,r,spread,back


def convert(x,table):
    xx,yy=table
    j = np.searchsorted(xx,x,side="right")
    assert j.min()>=1 and j.max()<len(xx)
    m = np.log(yy[j]/yy[j-1])/np.log(xx[j]/xx[j-1])
    return yy[j-1]*(x/xx[j-1])**m


def low_ratio(E,cos):
    c2=0.102573**2
    u=np.sqrt((cos**2+c2-0.068287*cos**.958633+0.0407253*cos**.817285)/(1+c2-0.068287+0.0407253))
    grid,weights=np.polynomial.legendre.leggauss(20)
    interval=.5*np.log(2000/E)
    x=E[:,None]*np.exp(interval[:,None]*(grid+1))
    d=1.1*x*u[:,None]
    v=weights*x*(x+3.64/u[:,None]**1.29)**-2.7
    return interval*np.sum(v*(1/(1+d/115)+.054/(1+d/850)),axis=1)


def integral(total,cos,curves):
    ans=np.zeros_like(total)
    taken=np.zeros_like(total,dtype=bool)
    p2=1/(total**2-MASS**2)
    for lo,step,tail in reversed(curves):
        m=(cos>=lo) & (~taken)
        if m.any():
            t=p2[m]
            assert np.min(t)>=step[0]
            ans[m]=np.interp(t,step,tail)
            short=m & (p2>step[-1])
            if short.any():
                m0=math.sqrt(1./step[-1]+MASS**2)
                ans[short] *= low_ratio(total[short],cos[short])/low_ratio(np.full(short.sum(),m0),cos[short])
            taken[m]=True
    assert np.all(taken)
    return ans


def slab(A,B,dx,origin):
    u=(A-origin)/dx
    v=(B-origin)/dx
    return np.minimum(u,v),np.maximum(u,v)


def geometry(s,raw,tab):
    rock,iron,curves=tab
    q=raw['q']
    rho=raw['rho']
    nx,ny,nz=raw['grid']
    u,e,n,r,spread,back=angular(q)
    c0,s0=np.cos(D*s['rotation_deg']),np.sin(D*s['rotation_deg'])
    x,y,low,high,w,h=s['box'][0]
    dx,dy,dz=s['shift']
    X,Y,Z=np.linspace(x-w/2,x+w/2,nx+1),np.linspace(y-h/2,y+h/2,ny+1),np.linspace(low+dz,high+dz,nz+1)
    cosmic=convert(convert(120*7.874/u,iron[::-1]),rock)
    assert u.min()>.49
    base=np.zeros_like(u)
    pieces=[]
    heights=[]
    columns=[]
    rows=[]
    nrows=0
    for pos in product([-.6096,0.,.6096],repeat=2):
        E0,N0=pos[0]+15.5,pos[1]+4.
        intercept=np.full_like(u,136.4)
        for slope,origin in [(e,E0),(n,N0)]:
            for sign in (-1,1):
                denom=math.tan(D*(90-53-10/60))+sign*slope
                v=np.divide(107.65-sign*origin,denom,out=np.full_like(u,np.inf),where=denom>0)
                intercept=np.minimum(intercept,v)
        ok=np.ones_like(u,dtype=bool)
        for a,b in ((-4.5,4.5),(-.5,3),(.5,3)):
            ok &= (abs(pos[0]+e*(a*.3048))<=b*.3048) & (abs(pos[1]+n*(a*.3048))<=.9144+1e-15)
        mv=convert(cosmic+rho*100*intercept/u,rock[::-1])+MASS
        assert np.min(u[ok])>=.525
        incoming=integral(mv[ok],u[ok],curves)
        fl=np.zeros_like(u)
        fl[ok]=incoming
        wt=fl*r[:,None]
        base+=wt
        ox=(E0-dx)*c0+(N0-dy)*s0
        oy=-(E0-dx)*s0+(N0-dy)*c0
        s1,s2=c0*e+s0*n,c0*n-s0*e
        assert np.min(abs(s1))>1e-12 and np.min(abs(s2))>1e-12
        a,b=slab(X[0],X[-1],s1,ox)
        aa,bb=slab(Y[0],Y[-1],s2,oy)
        before=np.maximum(np.maximum(a,aa),Z[0])
        after=np.minimum(np.minimum(b,bb),np.minimum(Z[-1],intercept))
        take=ok & (after-before>1e-12)
        if not raw['allow_migration']:
            take &= (u>=np.cos(35*D))
        i,j=np.nonzero(take)
        lengths=(after-before)[take]
        pieces.append(np.stack((i,j,intercept[take],lengths,fl[take],wt[take],cosmic[take],u[take])))
        px,py=s1[take],s2[take]
        z0=intercept[take]
        # Independent slab intersections for each candidate column. No sorting or midpoint voxel assignment.
        for ix,iy in product(range(nx),range(ny)):
            l0,l1=slab(X[ix],X[ix+1],px,ox)
            t0,t1=slab(Y[iy],Y[iy+1],py,oy)
            start=np.maximum(l0,t0)
            end=np.minimum(np.minimum(l1,t1),z0)
            keep=np.flatnonzero((end>start)&(start<Z[-1])&(end>Z[0]))
            H=np.minimum(end[keep,None],Z[None,1:])-np.maximum(start[keep,None],Z[None,:-1])
            ids,k=np.nonzero(H>1.e-12)
            rows.append(nrows+keep[ids])
            columns.append((ix*ny+iy)*nz+k)
            heights.append(H[ids,k]/lengths[keep[ids]])
        nrows+=len(lengths)
    mat=coo_matrix((np.concatenate(heights),(np.concatenate(rows),np.concatenate(columns))),shape=(nrows,nx*ny*nz)).tocsr()
    assert nrows==s['nrays'] and np.max(abs(mat@np.ones(nx*ny*nz)-1))<1e-7
    return mat,np.column_stack(pieces),spread(base),spread,back

def certify(s,raw,tab,design,divisions):
    A,rays,den,fwd,rev=geometry(s,raw,tab)
    idx,B,counts,proj=design
    assert den[idx].min()>0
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
    # This check requires neither a minimizer nor the original support-line construction.
    cert={}
    for kind,v in s['cases'].items():
        Y = np.array(v['y'])
        y = proj(kind,Y)
        difference = proj(kind,counts)
        x = np.array(v['x'])
        fill = np.zeros(len(x))
        K = s['air_cells']
        fill[np.argsort(-x,kind="stable")[:K]]=1.
        forecast=predict(fill)
        fit=proj(kind,forecast-counts)
        test=float(np.dot(fit,fit)-np.dot(difference,difference))
        np.testing.assert_allclose(test,v["true_binary"],rtol=0,atol=1e-6)
        observed=proj(kind,predict(x)-counts)
        np.testing.assert_allclose(observed,Y,rtol=0,atol=1e-7)
        probe=np.zeros((30,30))
        probe[idx]=2*scale*y
        c=rev(probe)[i,j]*wt
        degree=A @ x
        left=np.maximum(0.,degree-1./16)
        right=np.minimum(1.,degree+1./16)
        val=change(np.column_stack([left,right,np.ones(len(left))]))
        m=c*np.where(c>=0,(val[:,1]-val[:,0])/(right-left),val[:,2])
        correction=(forecast-counts-fit)/np.sqrt(B)
        comps,ncomps=label(fill.reshape(raw['grid']))
        sizes=sorted(np.bincount(comps.ravel())[1:].tolist(),reverse=True)
        raw_observed=math.fsum(counts**2)
        raw_model=math.fsum((counts-forecast)**2)
        profiled=math.fsum(fit**2)
        real=dict(min_change_into_background=-float(correction.max()),max_change_into_background=-float(correction.min()),
            raw_initial=raw_observed, raw_with_signal=raw_model, fitted_baseline=float(difference@difference),
            fitted_with_signal=profiled, predicted_extra=float(forecast@np.sqrt(B)), min_total=float(min(1+forecast/np.sqrt(B)-correction)),
            component_sizes=sizes,exact_missing_cells=math.fsum(sizes),fraction_exterior=float(np.mean(fill.reshape(raw['grid'])[:,:,-1])))
        assert sum(sizes)==K
        cert[kind]=dict(m=m,c=c,x=fill,delta=test,d=difference,y=Y,terms=[],witness=real)
    knots=np.linspace(0,1,divisions+1)[None,:]
    for k in range(0,len(i),650):
        w=slice(k,k+650)
        F=change(knots,w)
        assert np.min(np.diff(F,axis=1))>=-1.e-12
        for part in cert.values():
            c=part['c'][w,None]
            m=part['m'][w,None]
            # Directly test both signs and both endpoints. The ray derivative can jump at a table edge.
            lo=c*np.where(c>=0,F[:,:-1],F[:,1:])
            hi=m*np.where(m>=0,knots[:,1:],knots[:,:-1])
            part["terms"].append(math.fsum((lo-hi).min(axis=1)))
    out={}
    for kind,v in cert.items():
        costs=np.sort(A.T@v['m'])
        r,y=v['d'],v['y']
        constant=math.fsum(v['terms'])-2*math.fsum(y*r)
        b=np.r_[0.,np.cumsum(costs)]+constant
        a=math.fsum(y*y)
        ref=math.fsum(r*r)
        threshold=2*math.sqrt(ref*a)
        alpha=max(0.,b[K])/(2*a)
        lower=float(alpha*b[K]-alpha**2*a-ref)
        assert lower < v["delta"]+1e-7
        final=int(np.where(b<=threshold)[0].max())
        limit=(final+(threshold-b[final])/costs[final])/len(costs) if final<len(costs) else None
        out[kind]=dict(binary=v['witness'],alternate_lower=lower,binary_delta=v["delta"],lower_at_others_uses_same_witness=True,
                       largest_fraction_not_ruled_out_by_this_line=limit,
                       primary_lower=s["cases"][kind]["floor"][-1]["lower"])
        print(s['site'],kind,out[kind],flush=True)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ["result","csv","tables","out"]:
        p.add_argument("--"+arg,required=True,type=Path)
    p.add_argument("--intervals",type=int,default=256)
    a=p.parse_args()
    raw=json.loads(a.result.read_bytes())
    assert hashlib.sha256(a.csv.read_bytes()).hexdigest()==raw['input_sha256'][a.csv.name]
    tab=tables(a.tables,raw["input_sha256"])
    d=projectors(a.csv)
    out=dict(plan=raw['plan'],result_sha256=hashlib.sha256(a.result.read_bytes()).hexdigest(),
             verification="Independent slab geometry, erf blur, weighted least squares, measured spectrum and secant supports. No support-line helper imports. Fractions apply to the same fixed angular and cell grid, without probabilistic interpretation.",intervals=a.intervals,scores={})
    for k,s in raw['scores'].items():
        out['scores'][k]=certify(s,raw,tab,d,a.intervals)
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
