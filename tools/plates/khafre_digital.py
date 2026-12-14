"""High resolution repeat on the Bologna 78-1 and 79 plates.
See khafre_digital_plan.json for the predictions, source links and acceptance limits.
No inference of physical depth from artwork.
"""
import numpy as np, json, hashlib
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from khafre_views import (HERE,GROUND,TIPS,SIDES,CORNERS,MARKS,VERT,G,INDEX,array,
                         fit,norm,rms,plain,projection,evaluate,tri,warp,cast,invariant,proposals)

FILES=['khafre_digital_plan.json','khafre_digital_marks.json','khafre_views_marks.json','khafre_vertical_marks.json']
HASH={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in FILES}
PLAN,D=[json.loads((HERE/n).read_bytes()) for n in FILES[:2]]
assert HASH[FILES[0]]==D['plan_sha256']=='05485ac7282c33fd83d92ce54cf97f0a03cbb4c70b244db221ac913aa0c51a7e'
assert HASH[FILES[1]]=='f1a16f3d021a1a65bce61f18ca66212fdbc455327824b7dcf39288bd109c823d'
assert all(list(D[q])==list(m[q]) for m,keys in [(MARKS,['ground','tips']),(VERT,['lines','corners'])] for q in keys)
H,W=PLAN['height'],PLAN['width']
S=1280/W
XY=array(D['ground'])
AP=array(D['tips'])
LN=np.array(list(D['lines'].values()),float).transpose(1,0,2).reshape(2,-1,2,2)
CP=array(D['corners'])
NAMES=list(D['corners'])
FRONT=np.array([[NAMES.index(str(n)+k) for k in ['TL','TR']] for n in (22,27,28)])
GROUPS={'22':range(0,5),'27':range(9,15),'28':range(15,21)}
CENTER=np.array([W/2,H/2])


def upper_match(xy,ap,cp):
    # all training landmarks are in the upper band.
    source=np.concatenate((GROUND,TIPS),axis=1)
    target=np.concatenate((xy,ap),axis=1)
    source_names=list(MARKS['ground'])+['apex_'+k for k in MARKS['tips']]
    trans=[]
    checks=[]
    for j in range(2):
        keep=target[j,:,1] < .40*H
        m=fit(source[j,keep],target[j,keep])
        trans.append(m)
        delta=norm(warp(CORNERS[j],m)-cp[j])*S
        tc={}
        for k,ix in GROUPS.items():
            assert min(cp[j,ix,1])>.45*H
            tc[k]=dict(corners=[NAMES[i] for i in ix],miss=delta[ix],median=np.median(delta[ix]))
        checks.append(dict(train=[q for q,t in zip(source_names,keep) if t],
                           train_rms=rms(norm(warp(source[j,keep],m)-target[j,keep]))*S,
                           held=tc,passed=sum(q['median']<=10 for q in tc.values())>=2))
    return trans,checks


def transform(U,pts):
    return np.array([warp(p.reshape(-1,2),m).reshape(p.shape) for m,p in zip(U,pts)])


def ground_test(x):
    out=[]
    for a,b in [(x[0],x[1]),(x[1],x[0])]:
        miss=[]
        for i in range(len(a)):
            sel=np.arange(len(a))!=i
            miss.append(float(norm(warp(a[i],fit(a[sel],b[sel]))-b[i])*S))
        out.append(dict(miss_by_mark=dict(zip(MARKS['ground'],miss)),rms=rms(miss),passed=bool(rms(miss)<=10)))
    return out


def solve_joint(P,cp):
    pts=cp[:,FRONT.ravel()]
    x,err=tri(P,pts)
    free=-x[:,2].reshape(3,2).mean(axis=1)
    def constrained(t):
        return np.c_[t[:-1].reshape(6,2),np.full(6,t[-1])]
    start=np.r_[x[:,:2].ravel(),x[:,2].mean()]
    # Every point has its own plan location. The height is the only shared parameter.
    opt=least_squares(lambda t:(cast(P,constrained(t))-pts).ravel(),start,method='lm')
    assert opt.success
    x2=constrained(opt.x)
    res=cast(P,x2)-pts
    def per_edge(v):
        return np.sqrt(np.mean(norm(v).reshape(2,3,2)**2,axis=(0,2)))*S
    miss=per_edge(res)
    return dict(order=[22,27,28],depths=free,delta=free-free[0],joint=-x2[0,2],
                rms_free=per_edge(err),rms_joint=miss,per_point_pixels=norm(res)*S,
                passed=bool(max(abs(free-free[0]))<=.10 and max(miss)<=5))


def describe(P,cp):
    xyz,e=tri(P,cp)
    d,b=-xyz[:4,2].reshape(2,2).mean(axis=1)
    return dict(roof=d,bottom=b,delta=b-d,Q=invariant(d,b),ratio=d/(b-d),all_corner_heights=xyz[:,2],
                front22_rms_1280=rms(norm(e[:,:4]))*S,all_rms_1280=rms(norm(e))*S,
                joint=solve_joint(P,cp),rear21=[-xyz[i,2] for i in [5,6]])


def measure(uv,A,T,L,C):
    F=fit(A[0],A[1])
    m=G@np.linalg.inv(uv[0])
    b=evaluate(m,F,A[0],T,L,C)
    P=b['projection']
    r=describe(P,C)
    r.update(projection=P,wire=b['pyramids'],blocks=b['blocks'],shafts=b['shafts'],
             vertical=b['vertical'],offset=b['origin_en'])
    return r


def stress(uv):
    def row(x,t,l,c,i=None,skip=None,rematch=False):
        keep=np.arange(x.shape[1])!=(-1 if i is None else i)
        if rematch:u=upper_match(x,t,c)[0]
        else:u=uv
        h=fit(x[0,keep],x[1,keep])
        m=G@np.linalg.inv(u[0])
        P=projection(m,h,x[0],t,l,np.arange(l.shape[1])!=(-1 if skip is None else skip))[0]
        chosen=np.r_[0:4,9:11,15:17]
        z=-tri(P,c[:,chosen])[0][:,2].reshape(4,2).mean(axis=1)
        d,b,f,g=z
        return [d,b,b-d,invariant(d,b),d/(b-d),f,g,f-d,g-d]
    def table(rows):
        r=np.array(rows)
        return dict(min=r.min(0),median=np.median(r,axis=0),max=r.max(0))
    rr=D['stress']
    rng=np.random.default_rng(rr['seed'])
    def j(q):
        return q+rng.uniform(-rr['jitter_px'],rr['jitter_px'],q.shape)
    return dict(order=['roof22','base22','height22','Q','ratio','roof27','roof28','27-22','28-22'],
                note='Leave one map tie out of the inter-view fit only. The wire origin and existing upper registration remain fixed. Refit the upper registration on each jitter draw.',
                ground_omitted=table([row(XY,AP,LN,CP,i=i) for i in range(XY.shape[1])]),
                segment_omitted=table([row(XY,AP,LN,CP,skip=i) for i in range(LN.shape[1])]),
                jitter=table([row(j(XY),j(AP),j(LN),j(CP),rematch=True) for _ in range(rr['runs'])]))

def fit_pinhole(world,same=True,design='square'):
    # fit only ground points. Check the verticals separately.
    X=np.c_[world,np.zeros(len(world))]
    def K(f,aspect=1,dx=0,dy=0):
        return np.array([[f,0,CENTER[0]+dx],[0,aspect*f,CENTER[1]+dy],[0,0,1.]])
    def seed(B):
        p=np.linalg.solve(K(W),fit(world,B))
        p=p*(2/(np.linalg.norm(p[:,0])+np.linalg.norm(p[:,1])))
        a,b,t=p.T
        uv,s,v=np.linalg.svd(np.column_stack((a,b,np.cross(a,b))))
        return np.r_[Rotation.from_matrix(uv@v).as_rotvec(),t]
    init=np.r_[seed(XY[0]),seed(XY[1]),[np.log(W)]*(1 if same else 2)]
    if design=='aspect':init=np.r_[init,0.]
    if design=='center':init=np.r_[init,0.,0.]
    def decode(u):
        aspect=np.exp(u[-1]) if design=='aspect' else 1.
        dx,dy=u[-2:]*W if design=='center' else [0.,0.]
        mats=[]
        cams=[]
        for i in range(2):
            r=Rotation.from_rotvec(u[6*i:6*i+3]).as_matrix()
            t=u[6*i+3:6*i+6]
            f=np.exp(u[12 if same else 12+i])
            mat=K(f,aspect,dx,dy)@np.column_stack((r,t))
            axis=mat[:,2]
            vp=axis[:2]/axis[2]
            cams.append(dict(focal_x=f,fy_over_fx=aspect,principal=CENTER+np.array([dx,dy]),
                             camera_center=-r.T@t,vanishing_vertical=vp))
            mats.append(mat)
        return np.array(mats),cams
    def res(u):return (cast(decode(u)[0],X)-XY).ravel()
    lo=np.full(len(init),-np.inf)
    hi=np.full(len(init),np.inf)
    lo[12:(13 if same else 14)]=np.log(.2*W)
    hi[12:(13 if same else 14)]=np.log(6.*W)
    if design=='aspect':lo[-1],hi[-1]=np.log(.6),np.log(1.7)
    if design=='center':lo[-2:],hi[-2:]=-.2,.2
    result=least_squares(res,init,max_nfev=500,x_scale='jac',bounds=(lo,hi),ftol=1.e-11)
    assert result.success
    P,cams=decode(result.x)
    for j in range(2):
        assert np.min(X@P[j,2,:3]+P[j,2,3])>0
    test=cast(P,X)
    rms_surface=np.sqrt((norm(test-XY)**2).mean(axis=1))*S
    centers=[]
    for k in ['m','k','u']:
        a,b=world[INDEX[k+'_fl']],world[INDEX[k+'_fr']]
        if k=='u':ct=(a+b)/2+np.array([a[1]-b[1],b[0]-a[0]])/2
        else:ct=(a+world[INDEX[k+'_rr']])/2
        centers.append(ct)
    xyz,er=tri(P,AP)
    expected=np.c_[centers,[65.,137.,147.]]
    error=norm(cast(P,expected)-AP)*S
    height=xyz[1,2]
    scaled=P.copy()
    scaled[:,:,2]*=height
    for k,c in enumerate(cams):
        c['surface_rms']=rms_surface[k]
        c['apex_test_65_137_147']=error[k]
        seg=LN[k]
        dist=seg[:,0]-c['vanishing_vertical']
        v=seg[:,1]-seg[:,0]
        residual=(dist[:,0]*v[:,1]-dist[:,1]*v[:,0])/norm(dist)
        c['vertical_end_miss']=abs(residual)*S
        c['vertical_rms']=rms(residual)*S
    return dict(cameras=cams,limits='Fit uses ground only. Positions assume the printed texture has a metric ground projection. Heights 65/137/147 m are approximate comparison inputs only. Khufu wire center inferred from its front edge.',
                solver_optimality=result.optimality,active_bound_indices=np.flatnonzero(result.active_mask),
                apex_xyz=xyz,apex_miss_from_center_m=norm(xyz[:,:2]-centers),
                apex_rms_1280=rms(norm(er))*S,blocks_scaled_to_k_apex=describe(scaled,CP))


def run():
    U,held=upper_match(XY,AP,CP)
    r0=measure(U,XY,AP,LN,CP)
    r1=measure(U,*[transform(U,t) for t in (GROUND,TIPS,SIDES,CORNERS)])
    ground=warp(XY[0],G@np.linalg.inv(U[0]))-r0['offset']
    cams={k:fit_pinhole(ground,same,model) for k,same,model in
            [('same',True,'square'),('different',False,'square'),('aspect',False,'aspect'),('principal',False,'center')]}
    out=dict(hashes=HASH,limit='All errors are radial at width 1280 unless identified otherwise. Coordinates and axis fits are native pixels. Heights are multiples of the displayed Khafre apex rise unless stated. Image registration cannot validate a cavity.',
             upper=held,screen_to_digital=U,ground=ground_test(XY),primary=r0,transferred=r1,
             claims=proposals(),stress=stress(U),ground_en=ground,pinhole=cams)
    print(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=1,default=plain))


if __name__=='__main__':run()

