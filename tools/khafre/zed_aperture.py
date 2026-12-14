"""Detector-position integral for already fixed Khafre shapes.
https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7698961813
Three assumed coincidence planes from the run geometry, without undocumented
counter-edge removals or active-area corrections. Integrate over the common
rectangle for each direction, retaining the original count spread.
"""
from itertools import product
import numpy as np
from scipy.sparse import coo_matrix, vstack
from zed_outer import PLAN, arguments, load, shapes, held_out, j, z, law, reg, save
from zed_measured import change

FT=.3048
PLANES=((-4.5,4.5,3.),(-.5,3.,3.),(.5,3.,3.))


def aperture(e,n,order,legacy=False,margin=0.):
    def limits(s,k):
        lo=np.maximum.reduce([-(a[k]-margin)*FT-a[0]*FT*s for a in PLANES])
        hi=np.minimum.reduce([(a[k]-margin)*FT-a[0]*FT*s for a in PLANES])
        return lo,np.maximum(0.,hi-lo)
    x0,wx=limits(e,1)
    y0,wy=limits(n,2)
    scale=wx*wy/(6*FT)**2
    assert np.all((scale>=0.)&(scale<=1+1.e-9))
    avg=np.zeros_like(e)
    for ix,iy in product(range(order),repeat=2):
        if legacy:
            assert order==3 and margin==0.
            x,y=(ix-1)*.6096,(iy-1)*.6096
            area=np.ones_like(e)
            for h,w1,w2 in PLANES:
                area*=(abs(x+e*h*FT)<=w1*FT)&(abs(y+n*h*FT)<=w2*FT)
            X=np.full_like(e,x)
            Y=np.full_like(e,y)
        else:
            X,Y=x0+wx*((ix+.5)/order),y0+wy*((iy+.5)/order)
            area=scale
            for h,w1,w2 in PLANES:
                assert not ((area>0)&((abs(X+e*h*FT)>(w1-margin)*FT+1.e-12)|
                                  (abs(Y+n*h*FT)>(w2-margin)*FT+1.e-12))).any()
        avg+=area/order**2
        yield X+z.APP[0],Y+z.APP[1],area/order**2
    if not legacy:
        np.testing.assert_allclose(avg,scale,rtol=0,atol=2.e-13)


def chords(b,yaw,shift,x,y,e,n,height=0.,scale=1):
    # at a given direction the accepted detector position has moving bounds.
    L=np.full_like(e,z.TOP-height)
    for slope,off in [(e,x),(n,y)]:
        for sign in (-1.,1.):
            a=z.BATTER+sign*slope
            L=np.minimum(L,(z.SIDE-z.BATTER*height-sign*off)/np.where(a>0,a,1.e-14))
    cx,cy,bottom,top,w,h=b
    X,Y=x-shift[0],y-shift[1]
    s,c=np.sin(np.deg2rad(yaw)),np.cos(np.deg2rad(yaw))
    orig=(c*X+s*Y,c*Y-s*X)
    slope=(c*e+s*n,c*n-s*e)
    edges=[np.linspace(center-width/2,center+width/2,10*scale+1) for center,width in ((cx,w),(cy,h))]
    heights=np.linspace(bottom,top,40*scale+1)+shift[2]-height
    near=np.full_like(e,heights[0])
    far=np.minimum(L,heights[-1])
    for a,p,v in zip(edges,orig,slope):
        assert np.min(abs(v))>1.e-12
        t,u=(a[0]-p)/v,(a[-1]-p)/v
        near=np.maximum(near,np.minimum(t,u))
        far=np.minimum(far,np.maximum(t,u))
    ids=np.nonzero(far-near>1.e-12)[0]
    if not len(ids):
        return L,ids,None,None
    length=far[ids]-near[ids]
    knots=[near[ids,None],far[ids,None]]
    for a,p,v in zip(edges,orig,slope):
        knots.append((a[None,1:-1]-p[ids,None])/v[ids,None])
    knots.append(np.broadcast_to(heights[None,1:-1],(len(ids),len(heights)-2)))
    breaks=np.sort(np.clip(np.column_stack(knots),near[ids,None],far[ids,None]),axis=1)
    dt=np.diff(breaks,axis=1)
    i,k=np.nonzero(dt>1.e-12)
    mid=breaks[i,k]+dt[i,k]*.5
    t=ids[i]
    xy=[p[t]+v[t]*mid for p,v in zip(orig,slope)]
    cell=0
    for coord,edge in zip(xy+[mid],edges+[heights]):
        m=np.searchsorted(edge,coord,side="right")-1
        assert m.min()>=0 and m.max()<len(edge)-1
        cell=cell*(len(edge)-1)+m
    M=coo_matrix((dt[i,k]/length[i],(i,cell)),shape=(len(ids),4000*scale**3)).tocsr()
    np.testing.assert_allclose(M@np.ones(M.shape[1]),np.ones(len(ids)),rtol=0,atol=1.e-7)
    return L,ids,length,M


def energy(g,tables,rho=2.2):
    rock,iron,spectrum=tables
    u=g['u']
    add=law.threshold(law.threshold(g.get("iron_m",law.IRONT)*law.IRONRHO*100/u,iron[::-1]),rock)
    return u,100*rho/u,add,rock,spectrum,g['record']


def collect(a,row,tab,masks):
    _,key,box,yaw,shift,_=row
    e,n,u,s,_=z.rays(a.q)
    sn=np.broadcast_to(s[:,None],u.shape)
    total=np.zeros_like(u)
    lost=np.zeros_like(u)
    diff=np.zeros((masks.shape[1],*u.shape))
    recorded={}
    matrices=[]
    hcount=nrays=short=used=0
    low=1.e9
    min_cos=1.
    path_model=getattr(a,"path_model",None)
    for x,y,area in aperture(e,n,a.order,a.legacy,a.margin_ft):
        ok=area>0
        pos=np.flatnonzero(ok)
        east,north,height=getattr(a,"center",z.APP)
        L,ids,width,M=chords(box[0],yaw,shift,x[ok]+(east-z.APP[0]),y[ok]+(north-z.APP[1]),e[ok],n[ok],height,getattr(a,"scale",1))
        if path_model is not None:
            L,depth=path_model(L,x[ok],y[ok],e[ok],n[ok],u[ok],wt=area[ok]*sn[ok])
            inc=energy(dict(u=u[ok],iron_m=depth,record=None),tab)
            E=law.MASS+law.threshold(inc[1]*L+inc[2],tab[0][::-1])
        else:
            E=law.energy(L,u[ok],2.2,tab)
        F,bad=law.measured(E,u[ok],tab[2])
        wt=F*area[ok]*sn[ok]
        total[ok]+=wt
        lost[ok]+=wt*bad
        min_cos=min(min_cos,u[ok].min())
        if M is None:
            continue
        where=pos[ids]
        g=dict(cap=width,path=L[ids],record=F[ids],flux=wt[ids],u=u[ok][ids],index=where)
        if path_model is not None:
            g["iron_m"]=depth[ids]
        stuff=energy(g,tab)
        Emin=law.MASS+law.threshold((g['path']-width)*stuff[1]+stuff[2],tab[0][::-1])
        invalid=law.measured(Emin,g['u'],tab[2])[1]
        short+=int(invalid.sum())
        low=min(low,Emin.min())
        nrays+=len(ids)
        hcount+=int((g['u']<np.cos(np.deg2rad(35))).sum())
        values,bad=change(g,stuff,slice(None),(M@masks)*width[:,None])
        assert np.isfinite(values).all() and min(values.ravel())>-1.e-10
        used+=int(bad.any(axis=1).sum())
        diff.reshape(masks.shape[1],-1)[:,where]+=values.T*wt[ids]
        if not a.replay_only:
            matrices.append(M)
            for k,v in g.items():
                recorded.setdefault(k,[]).append(v)
    stats=dict(rays=nrays,outside35=hcount,min_cos=min_cos,short_at_full=short,
               extrapolated_at_least_one_example=used,lowest_GeV=low)
    geom=None
    if not a.replay_only:
        g={k:np.concatenate(v) for k,v in recorded.items()}
        g.update(q=a.q,shape=u.shape,low=short)
        geom=g,energy(g,tab),vstack(matrices,format="csr")
    return total,lost,diff,stats,geom
def run(a):
    (data,d,m),raw,joint,files,rows,tab,_=load(a)
    compare,null=held_out(data,d,m)
    report=dict(plan=PLAN,q=a.q,order=a.order,margin_ft=a.margin_ft,legacy=a.legacy,source_hash=files,
                replay=a.replay_only,steps=a.steps,intervals=a.intervals,sites={},
                definition="Integrate over the footprint passing all three coincidence planes for each true angle, with two-degree spread to the observed bins. In projected, multiply both fluxes by the extra cosine appropriate for a horizontal area. Neither scenario reconstructs actual historical cuts or internal gaps.")
    up=z.rays(a.q)[2]
    for key in a.sites:
        samples=list(shapes(joint,key))
        masks=np.column_stack([v[2] for v in samples])
        total,lost,diff,stats,geom=collect(a,rows[key],tab,masks)
        stats["variants"]={}
        for variant,cos in [("flat",np.ones_like(up)),("projected",up)]:
            den,extrap=z.integrate(np.stack([total*cos,lost*cos]),a.q,2)
            w=den[data["idx"]]
            assert w.min()>0
            predicted=z.integrate(diff*cos,a.q,2)[:,data["row"],data["col"]]*(np.sqrt(data["b"])/w)
            out=dict(cases={},extrapolation=float(data['b']@(extrap[data["idx"]]/w)/data['b'].sum()),
                     smallest_den=min(w))
            for row,(group,name,mask,v) in enumerate(samples):
                y=predicted[row]
                L=v["fit_cap"]
                r=compare(y,L)
                if a.legacy and variant=="flat" and group=="extended" and a.q==9:
                    assert abs(r["change"]["inner"]-v["example"]["delta"][str(L)])<1.e-6
                out["cases"][group+"/"+name]=r
                if name in ('0.15/any','0.2/any','None/any','None/equal') and group=="extended":
                    print(key,variant,name,*[round(r["change"][k],3) for k in ('inner','outer','refit')],flush=True)
            stats["variants"][variant]=out
            if a.replay_only:
                continue
            g,stuff,M=geom
            local=dict(g,flux=g["flux"]*cos.ravel()[g["index"]],den=w)
            forward,back,_=reg.projector(local,data,"raw")
            def actual(x):
                f=change(local,stuff,slice(None),((M@x)*local["cap"])[:,None])[0]
                return forward(f[:,0])
            for i in (0,4,11):
                np.testing.assert_allclose(actual(masks[:,i]),predicted[i],atol=1e-6,rtol=0)
            fit,_=j.background(data)
            baseline={L:null[str(L)]["refit"] for L in j.CAPS}
            x=np.array(raw["extended"]["scores"][key]["cases"]["quad"]["x"])
            a.families=((.15,"any"),(None,"any"),(None,"equal"),(None,"floor"))
            j.solve(a,x,data,local,stuff,M,forward,back,actual,fit,baseline,out,key)
        report["sites"][key]=stats
        save(a.out,report)


if __name__=="__main__":
    parser=arguments()
    parser.add_argument("--order",type=int,default=3)
    parser.add_argument("--legacy",action="store_true")
    parser.add_argument("--margin-ft",type=float,default=0.)
    run(parser.parse_args())
