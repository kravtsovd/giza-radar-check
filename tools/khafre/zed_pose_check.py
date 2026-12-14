"""Independent geometry and volume checks at a chamber-compatible detector location.
https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7700080888
"""
import argparse,hashlib,json
from pathlib import Path
from itertools import product

import numpy as np
from scipy.sparse import coo_matrix
from zed_shared_check import angular,convert,integral,slab,MASS,D,projectors,tables
from zed_volume_check import verify


def aperture(u,e,n,q):
    # find allowed midpoint positions in feet, accounting for all three plane sizes. Apply projected area exactly once.
    def endpoints(s,half):
        lo=np.maximum(4.5*s-half,-3.+abs(s)/2)
        hi=np.minimum(4.5*s+half,3.-abs(s)/2)
        return lo,np.maximum(0.,hi-lo)
    x,dx=endpoints(e,4.5)
    y,dy=endpoints(n,3.)
    beam=u*dx*dy/(q*q*36)
    good=np.nonzero(beam>0)
    for a,b in product((np.arange(q)+.5)/q,repeat=2):
        yield good,(x[good]+dx[good]*a)*.3048,(y[good]+dy[good]*b)*.3048,beam[good]


def along_line(x,y,e,n,z0):
    top=136.4-z0
    h=np.full_like(x,top)
    m=1/np.tan((53.+1./6.)*D)
    # The same origin must lie inside the chamber and the surface. Start at the detector's mid-plane.
    for slope,o in [(e,x),(n,y)]:
        for side in [-1,1]:
            rate=m+side*slope
            h=np.minimum(h,np.divide(107.65-side*o-m*z0,rate,out=np.full_like(x,np.inf),where=rate>0))
    X=x-8.536305
    Y=y-4.27
    room_x=slab(-14.16431/2,14.16431/2,e,X)
    room_y=slab(-4.97459/2,4.97459/2,n,Y)
    assert np.max(room_x[0])<0 and np.max(room_y[0])<0
    w=np.minimum(room_x[1],room_y[1])
    for side in [-1.,1.]:
        den=3+side*2*n
        w=np.minimum(w,np.divide(10.04-3*z0-2*side*Y,den,out=np.full_like(x,np.inf),where=den>0))
    return h,w


def absorber(x,y,e,n):
    # Track backwards from the detector to find the exit from either an iron side or its base.
    leave=np.minimum(slab(-.9144,.9144,-e,x)[1],slab(-.9144,.9144,-n,y)[1])
    return np.minimum(leave,1.3716)-.1524


def geometry(s,raw,tab):
    rock,iron,curves=tab
    nx,ny,nz=raw['grid']
    up,EW,NS,r,spread,back=angular(raw["q"])
    east,north,z0=raw["center"]
    c0,s0=np.cos(D*s['rotation_deg']),np.sin(D*s['rotation_deg'])
    x,y,low,high,w,h=s['box'][0]
    dx,dy,dz=s['shift']
    X,Y,Z=np.linspace(x-w/2,x+w/2,nx+1),np.linspace(y-h/2,y+h/2,ny+1),np.linspace(low+dz-z0,high+dz-z0,nz+1)
    base=np.zeros_like(up)
    pieces,rows,columns,heights=[],[],[],[]
    nrows=0
    for (I,J),a,b,beam in aperture(up,EW,NS,raw['order']):
        E0,N0=east+a,north+b
        u,e,n=up[I,J],EW[I,J],NS[I,J]
        intercept,air=along_line(E0,N0,e,n,z0)
        block=absorber(a,b,e,n)
        assert air.min()>0 and np.max(air)<Z[0]+1e-9 and block.min()>0
        cosmic=convert(convert(block*100*7.874/u,iron[::-1]),rock)
        mv=convert(cosmic+raw['rho']*100*(intercept-air)/u,rock[::-1])+MASS
        fl=integral(mv,u,curves)
        wt=fl*r[I]*beam
        base[I,J]+=wt
        ox=(E0-dx)*c0+(N0-dy)*s0
        oy=-(E0-dx)*s0+(N0-dy)*c0
        s1,s2=c0*e+s0*n,c0*n-s0*e
        aa,bb=slab(X[0],X[-1],s1,ox)
        cc,dd=slab(Y[0],Y[-1],s2,oy)
        low_end=np.maximum(np.maximum(aa,cc),Z[0])
        high_end=np.minimum(np.minimum(bb,dd),np.minimum(Z[-1],intercept))
        take=high_end-low_end>1.e-12
        lengths=(high_end-low_end)[take]
        pieces.append(np.stack((I[take],J[take],(intercept-air)[take],lengths,fl[take],wt[take],cosmic[take],u[take])))
        px,py=s1[take],s2[take]
        ox,oy=ox[take],oy[take]
        z0cap=intercept[take]
        # Independent slab intersections for each candidate column. No sorting or midpoint voxel assignment.
        for ix,iy in product(range(nx),range(ny)):
            l0,l1=slab(X[ix],X[ix+1],px,ox)
            t0,t1=slab(Y[iy],Y[iy+1],py,oy)
            start=np.maximum(l0,t0)
            end=np.minimum(np.minimum(l1,t1),z0cap)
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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("result","tables","csv","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--intervals",type=int,default=384)
    a=p.parse_args()
    doc=json.loads(a.result.read_text())
    raw=json.loads((a.result.parent/"share178f.json").read_text())
    assert raw["q"]==doc["q"]==9 and raw["allow_migration"]
    assert hashlib.sha256(a.csv.read_bytes()).hexdigest()==raw["input_sha256"][a.csv.name]
    for key in ("grid","center","order"):
        raw[key]=doc[key]
    assert doc["order"]==3 and abs(doc["ridge"]-10.04/3)<1.e-10
    tab=tables(a.tables,raw["input_sha256"])
    design=projectors(a.csv,True)
    out=dict(digest=hashlib.sha256(a.result.read_bytes()).hexdigest(),center=raw["center"],
        check="Replay each binary candidate. New slab intersections, detector weights, chamber exits, absorber depths, secants and bisection. Same physical assumptions and counts.",
        intervals=a.intervals,sites={})
    for key,entry in doc["sites"].items():
        place=dict(raw["scores"][key],nrays=entry["nrays"])
        out["sites"][key]=verify(entry,place,raw,tab,design,a.intervals,geometry)
    a.out.write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

