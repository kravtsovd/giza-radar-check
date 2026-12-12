"""A continuous-frequency and continuous-phase check of one numerical claim.

See continuum-plan.json. The published threshold is evaluated at its original
71 Fourier ordinates. Only the injected sinusoid varies continuously. Reports
separate interpolation, harmonic and numerical allowances. No interval BLAS.
"""
from __future__ import annotations
import math, argparse, time
from scipy.special import jv
from gram import load_products
from response import *

K=4
ORDER=9
SLACK=1.e-8
BETA=60./UM

def sums(products):
    s={k:sum(products[group][k] for group in NAMES) for k in ['SS','SR','RR']}
    e=float(s['SS'].sum().real)
    return {k:np.ascontiguousarray(x/e) for k,x in s.items()}

def budgets(g,t):
    # bound a scalar divided difference in the complex plane before comparing the norm of control ordinates.
    n=len(t)
    w=blackman(n)
    omega=2*np.pi*np.max(abs(t))
    a=g['SR']
    b=g['RR']
    line=lambda weight:float(np.sum(abs(weight[:,None]*a))+np.sum(abs(weight*a.sum(axis=0).conj())))
    pair=lambda weight:float(np.sum(abs(weight[:,None]*b)))
    x=BETA/2
    h=np.arange(-K,K+1)
    orders=np.abs(h)
    coeff=np.array([math.exp(x*x)*x**p/math.factorial(int(p)) if p else math.expm1(x*x) for p in orders])
    tail=float(2*math.exp(x*x)*x**(K+1)/math.factorial(K+1)/(1-x/(K+2)))
    norm1=line(w)
    norm2=pair(w)
    trunc=tail*(norm1+(2*BETA+tail)*norm2)
    first=np.sum(coeff*(omega*orders)**ORDER)
    second=np.sum(np.outer(coeff,coeff)*(omega*(orders[:,None]+orders))**ORDER)
    derivative=first*norm1+second*norm2
    lower=1-line(np.ones(n))*BETA-pair(np.ones(n))*BETA**2
    assert lower>.5
    return dict(energy_lower=lower,linear_norm=norm1,bilinear_norm=norm2,harmonic_tail=tail,
                harmonic_margin=trunc,derivative_bound=derivative,arithmetic_margin=SLACK,omega=omega)

def nodes(n):
    q=(1+np.cos(np.pi*(np.arange(n)+.5)/n))/2
    A=np.array([math.comb(n-1,r)*q**r*(1-q)**(n-1-r) for r in range(n)]).T
    return q,np.linalg.inv(A),np.linalg.cond(A)

def coefficients(g,t,f):
    # The Fourier coefficient index of d_i conjugate(d_j) is i-j.
    order=np.arange(-K,K+1)
    c=jv(order,BETA)
    c[K]-=1
    d=np.exp(2j*np.pi*t[:,None,None]*f[None,:,None]*order[None,None,:])*c
    n=len(t)
    q=d.conj().reshape(n,-1)
    u=g['SR'].dot(q).reshape(d.shape)
    w=g['RR'].dot(q).reshape(d.shape)
    r=np.zeros((*d.shape[:2],4*K+1),complex)
    r[:,:,2*K]=g['SS'].sum(axis=1)[:,None]
    r[:,:,K:3*K+1]+=u[:,:,::-1]+d*g['SR'].sum(axis=0).conj()[:,None,None]
    for j in range(2*K+1):
        r[:,:,j:j+2*K+1]+=d[:,:,j,None]*w[:,:,::-1]
    return r

def bound(det,g,record,budget,subdivision):
    grid=det.f[det.w]
    edge=np.r_[2.06,(grid[1:]+grid[:-1])/2,2.60]
    X,transform,condition=nodes(ORDER)
    geoms=np.array([[k,lo,hi] for k,(a,b) in enumerate(zip(edge,edge[1:])) for lo,hi in zip(
                   np.linspace(a,b,subdivision+1)[:-1],np.linspace(a,b,subdivision+1)[1:])])
    assert geoms[0,1]==2.06 and geoms[-1,2]==2.6 and np.array_equal(geoms[:-1,2],geoms[1:,1])
    E=np.ascontiguousarray(np.vstack([det.A[det.ctrl],det.A[det.w]]))
    rows=[]
    for splits in np.array_split(geoms,max(1,len(geoms)//3)):
        xs=splits[:,1,None]+X[None,:]*(splits[:,2]-splits[:,1])[:,None]
        coeff=coefficients(g,det.t,xs.flatten())
        Y=E.dot(coeff.reshape(len(det.t),-1)).reshape(len(E),len(splits),ORDER,-1)
        for i,(k,left,right) in enumerate(splits):
            vals=Y[:,i].transpose((1,0,2)).copy().reshape(ORDER,-1)
            B=transform.dot(vals).reshape(ORDER,len(E),-1)
            target=B[:,579+int(k),:]
            id1=2*K+1
            direction=np.exp(-1j*np.angle(target[:,id1].mean()))
            main=(direction*target[:,id1]).real
            leaks=abs(target).sum(axis=1)-abs(target[:,id1])
            control=np.sqrt(np.mean(abs(B[:,:579])**2,axis=1)).sum(1)
            # Bernstein weights are nonnegative and sum to one. The direction is fixed for the cell.
            gap=budget['derivative_bound']*((right-left)/2)**ORDER/(2**(ORDER-1)*math.factorial(ORDER))
            error=budget['harmonic_margin']+gap+SLACK
            # Taking the smallest ratio of matched coefficients is sharper than independent numerator/denominator bounds.
            lower=(main-leaks-error)/(control+error)
            rows.append(dict(index=int(k),tested_Hz=grid[int(k)],interval=[left,right],
                          interpolation=gap,margin=error,main_min=main.min(),leaks_max=leaks.max(),
                          control_rms_max=control.max(),M_lower=lower.min(),
                          M_lower_curves=lower,critical_coefficient=int(lower.argmin())))
    minimum=min(x['M_lower'] for x in rows)
    return dict(cells=rows,M_lower=minimum,condition=condition,splits=subdivision,
                passes=bool(minimum>2.85),worst_cell=min(range(len(rows)),key=lambda k:rows[k]['M_lower']))

def compare_grid(det,g,record):
    biggest=0.
    for name in ['rigid_60']:
        A=np.array(record['cases'][name]['detail']['M']).reshape(-1,20)
        for i,f in enumerate(record['frequencies_Hz']):
            coef=coefficients(g,det.t,np.array([f]))[:,0,:]
            values=coef.dot(np.exp(1j*np.outer(np.arange(-2*K,2*K+1),PHASE)))
            measured=abs(det.A.dot(values))
            ratio=measured[det.w].max(0)/np.sqrt((measured[det.ctrl]**2).mean(0))
            biggest=max(biggest,float(max(abs(ratio-A[i]))))
    assert biggest<1e-6
    return biggest

def main():
    args=argparse.ArgumentParser()
    args.add_argument('--work',type=Path,required=True)
    args.add_argument('--out',type=Path,required=True)
    a=args.parse_args()
    plan=HERE/'continuum-plan.json'
    assert sha(plan)=='dfb24044eb6c46b029df9d4afca7a7b68e459aa91ad0bfa41f03a4a7e70f1286'
    record=read(HERE/'challenge.json')
    assert record['products']==sha(a.work/'products.json')
    t,products=load_products(a.work)
    g=sums(products)
    del products
    det=Detector(t)
    budget=budgets(g,t)
    print(budget,flush=True)
    check=compare_grid(det,g,record)
    print('difference on 1500 trials',check,flush=True)
    result=dict(code=sha(Path(__file__)),plan=sha(plan),grid=sha(HERE/'challenge.json'),
                    degree=ORDER-1,highest_motion_harmonic=K,budget=budget,maximum_grid_difference=check,
                    limits='Bound on an imposed 60 micron rigid sinusoid on this fixed background. Interpolation and harmonic truncation have analytic allowances. Floating point allowance is a separate numerical choice, not interval arithmetic.')
    for splits in (1,2,4):
        r=bound(det,g,record,budget,splits)
        result[str(splits)]=r
        print(splits,r['M_lower'],r['worst_cell'],flush=True)
        if r['passes']:break
    save(a.out,simple(result))

if __name__=='__main__':main()

