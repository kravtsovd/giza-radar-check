"""More precise conservative limits on plan alignment under pixel perturbations.

Expand signed areas as polynomials of bounded pixel offsets. Bound the support
of the projected points in fixed directions, then solve the assignment.
"""
# repeated vertex errors cancel in the area ratios before interval bounding.
from termini_bounds import *
from itertools import permutations
from pathlib import Path

def area_poly(x,d,ids):
    # Four corners plus the point. Each has two independent centered errors.
    out={}
    for a,b in zip(ids,ids[1:]+ids[:1]):
        for j,k in [(0,1),(1,0)]:
            sign=1-2*j
            u,v=1<<(4*(2*a+j)),1<<(4*(2*b+k))
            for idx,l,r in [(0,x[a,j],x[b,k]),(u,d[a],x[b,k]),(v,x[a,j],d[b]),(u+v,d[a],d[b])]:
                out[idx]=out.get(idx,0.)+sign*l*r
    return {k:v for k,v in out.items() if v!=0}

def mul(left,right):
    a={}
    for k,v in left.items():
        for i,j in right.items():
            a[k+i]=a.get(k+i,0.)+v*j
    return a

def polys(sq,pt,ed,ep):
    co=np.vstack([sq,pt])
    x=(co-co[:4].mean(0))/256.
    d=np.r_[np.broadcast_to(ed,(4,)),ep]/256.
    p={}
    def f(t):
        if t not in p:p[t]=area_poly(x,d,t)
        return p[t]
    def triple(a,b,c):return mul(f(a),mul(f(b),f(c)))
    l=triple((3,0,4),(2,3,1),(1,2,0))
    r=triple((1,2,4),(2,3,0),(3,0,1))
    b=triple((0,1,4),(3,0,2),(2,3,1))
    t=triple((2,3,4),(3,0,1),(0,1,2))
    ix=sorted(set(l)|set(r)|set(b)|set(t))
    assert ix[0]==0
    terms=np.array([[item.get(j,0.) for j in ix] for item in (l,r,b,t)])
    den=terms[0]+terms[1]
    np.testing.assert_allclose(den,terms[2]+terms[3],atol=1.e-10)
    arr=np.vstack((terms[0],terms[2],den))/den[0]
    return arr

def support(c,p,dc,dp,angles):
    # The denominator is 1 + D with |D| bounded by the sum of the
    # absolute coefficients. For direction n, reduce by the nominal
    # projection first to preserve coupled changes in u and v.
    dirs=np.column_stack([np.cos(angles),np.sin(angles)])
    out=[]
    for q in p:
        mat=polys(c,q,dc,dp)
        den=1-np.abs(mat[2,1:]).sum()
        if den<.01:raise ValueError('unstable denominator')
        z=mat[:2,0]
        residual=mat[:2,1:]-z[:,None]*mat[2,1:]
        rad=np.abs(np.einsum('ai,ij->aj',dirs,residual)).sum(1)/den
        out.append((dirs@z+rad+1e-10)*SIDE)
    return np.array(out)

def run(screen,d1,d2,d3,n=64):
    assert n%4==0
    angles=np.arange(n)*(2*np.pi/n)
    a=support(top.C,top.tips,d1,d1,angles)
    b=support(DEEP,screen,d2,d3,angles)
    dirs=np.column_stack([np.cos(angles),np.sin(angles)])
    turns=[]
    for g in SYMS:
        mat=fit(U[g],U)
        u=dirs@mat[:2,:2]
        select=np.round(np.arctan2(u[:,1],u[:,0])/(2*np.pi)*n).astype(int)%n
        np.testing.assert_allclose(dirs[select],u,atol=1.e-12)
        positive=b[:,select]+SIDE*(dirs@mat[:2,2])
        # |x-y| >= n.(x-y) >= -h_x(-n) - h_y(n).
        gap=np.maximum(0,(-np.roll(a,n//2,axis=1)[:,None,:]-positive[None,:,:]).max(2))
        opt=threshold_match(gap)
        j=linear_sum_assignment(gap*gap)
        turns.append(dict(symmetry=g,max_lower=float(opt),rms_lower=float(np.mean(gap[j]**2)**.5),
                count_upper_10=int((gap[linear_sum_assignment((gap>10).astype(int))]<=10).sum()),
                count_upper_20=int((gap[linear_sum_assignment((gap>20).astype(int))]<=20).sum()),
                gap=gap))
    return dict(plan_tolerance=d1,lower_tolerance=d2,screen_tolerance=d3,
        max_lower=min(t['max_lower'] for t in turns),rms_lower=min(t['rms_lower'] for t in turns),
        count_upper_10=max(t['count_upper_10'] for t in turns),count_upper_20=max(t['count_upper_20'] for t in turns),
        turns=turns)

def check():
    rng=np.random.default_rng(8017)
    sq,pt=DEEP,DEEP.mean(0)
    dc,dp=[3,3,3,8],4
    arr=polys(sq,pt,dc,dp)
    a=np.arange(64)*2*np.pi/64
    limit=support(sq,pt[None,:],dc,dp,a)[0]
    for i in range(36):
        s=sq+rng.uniform(-1,1,(4,2))*np.array(dc)[:,None]
        p=pt+rng.uniform(-dp,dp,2)
        q=project(fit(s,U,'projective'),p)*SIDE
        assert np.max(q@np.array([np.cos(a),np.sin(a)])-limit)<0.

def main():
    check()
    q=json.loads((HERE/'termini_result.json').read_text())
    s=np.asarray(q['observed_centers_px'])
    out=[]
    for err in [(0,0,0),(2,0,0),(2,2,0),(2,2,2),(2,2,4),(2,4,4),(2,[3,3,3,8],4),(2,5,6),(5,5,5),(2,8,4),(2,10,4)]:
        try:r=run(s,*err)
        except ValueError as e:
            if 'unstable denominator' not in str(e):raise
            print(err,'unstable')
            out.append(dict(tolerances=err,unbounded=True))
            continue
        out.append(r)
        print(err,round(r['max_lower'],3),round(r['rms_lower'],3),r['count_upper_10'],r['count_upper_20'])
    nominal=q['models']['main_projective']['summary']['metres_worst']['value']
    assert 0<=nominal-out[0]['max_lower']<.06
    return dict(software_sha256=digest(Path(__file__)),base=digest(HERE/'termini_result.json'),
        rule='Allow independent perturbations of each pixel coordinate in each listed box. The screen tolerance includes any residual error after inter-image registration. Use one square projection per panel. This is a conditional sensitivity calculation. It is not a calibrated error distribution.',
        method='Expand the four unnormalized triangle products for u, 1-u, v and 1-v as polynomials in ten errors scaled to [-1,1]. Divide by the nominal common denominator. Bound changes along 64 unit directions by the sum of absolute nonconstant residual coefficients over a lower bound for the denominator. This enlarges the reachable set. Compute lower bounds on distances with supporting lines. Then minimize the worst distance over every assignment and square symmetry. Double-precision calculations. The nominal lower bound may be slightly under the exact value from the direct calculation.',
        tests=out)

if __name__=='__main__':save(HERE/'termini_support.json',main())
