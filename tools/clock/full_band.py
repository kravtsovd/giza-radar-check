"""Check what averaging two windows hides about an isolated finite chirp.
https://github.com/kravtsovd/giza-radar-check/issues/7#issuecomment-7669803928
No echoes or field labels. The complete grid refers to all bins for the declared input spectrum.
"""
from finite import (Pulse,ORD,F,Z,BETA,Path,ArgumentParser,save,filehash,ROOT,DAYS,np,jv)
from scipy.linalg import svd as scipy_svd
from scipy.linalg.blas import zgemm

PLAN=ROOT/'full_band_plan.json'
assert filehash(PLAN)=='f206bee89c590be2459fef81c16e8336b15d3c73fda2b17579cec73e3b18819c'
assert np.array_equal(ORD,np.arange(-6,7))


def times(a,b):
    return zgemm(1.,np.asarray(a,complex),np.asarray(b,complex))


def energy(a):return float(np.sum(abs(a)**2))


def system(p,hz):
    n=ORD[None,:]
    f=p.f[:,None]
    h=n*hz
    rf=f-h
    shift=p.ratio(f,h)
    nonlinear=jv(n,BETA*rf)*shift
    nonlinear[:,6]-=1.
    linear=np.where(abs(n)==1,.5*n*BETA*rf*shift,0.)
    basis=np.exp(Z*(f-p.fc)*(hz/p.slope)*np.arange(-2,3))
    base=np.zeros_like(nonlinear)
    a=.5*BETA*p.fc*np.exp((-1j*np.pi/p.slope)*hz**2)
    base[:,7]=a*basis[:,3]
    base[:,5]=-a*basis[:,1]
    return np.column_stack([basis,base,nonlinear,linear])


def projections(r):
    # Keep the cutoff fixed. Do not invert the nearly singular directions that it removes.
    u,s,vh=scipy_svd(r,full_matrices=False,lapack_driver='gesvd')
    keep=s>s[0]*1.e-12
    a=u[:,keep].conj().T
    inverse=times(vh[keep].conj().T/s[keep],a)
    return s,int(keep.sum()),inverse,u[:,keep]


def solves(x):
    basis=x[:,:5]
    fixed,nonlinear,linear=np.split(x[:,5:],3,axis=1)
    true=np.column_stack((nonlinear,linear))
    # An independent phase grid with more than twice the largest harmonic separates every order in energy.
    phase=np.exp(Z*np.outer(ORD,(np.arange(17)+.37)/17))
    rows={}
    for key,cols in [('A',[]),('B',[1,3]),('C',[1,2,3]),('D',list(range(5)))]:
        if key=='A':
            fit=np.column_stack((fixed,fixed))
            info={}
        else:
            b=np.asfortranarray(basis[:,cols])
            s,r,pinv,Q=projections(b)
            c=times(pinv,true)
            fit=times(b,c)
            via=times(Q,times(Q.conj().T,true))
            projerr=np.sqrt(energy(fit-via)/energy(true))
            # Cross-check with NumPy's independent least-squares driver on the same columns.
            c2,_,rank,_=np.linalg.lstsq(b,true,rcond=1.e-12)
            diff=np.sqrt(energy(times(b,c2)-fit)/energy(true))
            assert rank==r and max(projerr,diff)<1.e-7,(r,rank,projerr,diff)
            info=dict(singular=s,rank=r,columns=len(cols),condition=s[0]/s[r-1],
                      projection_rms=projerr,second_solve_rms=diff,
                      peak_coefficient_bound=[np.sum(abs(cc),axis=1).max() for cc in np.split(c,2,axis=1)])
        for name,target,approx in zip(['nonlinear','linear'],[nonlinear,linear],np.split(fit,2,axis=1)):
            residual=target-approx
            denom=energy(target)
            static=energy(basis[:,2])
            power=energy(residual)
            direct=energy(times(residual,phase))/phase.shape[1]
            delta=abs(direct-power)/denom
            assert delta<1.e-12
            info[name]=dict(unexplained=power/denom,relative_static=power/static,modulation=denom/static,
                      norm_check=delta,rms_error=np.sqrt(power/denom))
        rows[key]=info
    return rows


def experiment(p,hz):
    grid=system(p,hz)
    n=len(p.f)
    w=abs(p.spec(p.f))**2
    w=w/w.mean()
    x=grid*np.sqrt(w[:,None])
    out={}
    for name,spec in [('uniform',grid),('power',x)]:
        out[name]=dict(full=solves(spec),middle=solves(spec[n//4:3*n//4]))
    scale=p.scale[[0,len(p.scale)//2,-1]]
    report=[]
    for size in [2,3,4,8]:
        width=2*p.width/size
        fc=p.fc-p.width+(np.arange(size)+.5)*width
        for k,b in enumerate(scale):
            dist=(p.f*b-fc[:,None])*(2/width)
            hann=np.where(abs(dist)<1,.5+.5*np.cos(np.pi*dist),0.)
            assert np.max((hann>0).sum(axis=0))==1
            for key,weights in [('flat',hann),('matched',hann*w)]:
                h=weights/weights.sum(axis=1)[:,None]
                reduced=times(h,grid)
                outcome=solves(reduced)
                assert abs(reduced[:,2]-1).max()<1.e-10
                if size==2:
                    assert outcome['B']['rank']==2 and outcome['B']['nonlinear']['rms_error']<1.e-10
                report.append(dict(size=size,operator=key,position=k,projection=b,solutions=outcome))
    return dict(hz=hz,grid=out,windows=report)


def run(args):
    out=dict(plan=filehash(PLAN),program=filehash(Path(__file__)),pulse=filehash(ROOT/'finite.py'),
        summary='A prescribes phase and amplitude on two offsets. B fits those two gains. C also frees the center. D fits orders -2 through 2. Energies refer to a unit point after subtracting the stationary response. Coefficient bound uses the sum of absolute Fourier coefficients.',records={})
    for day in DAYS:
        p=Pulse(args,day)
        out['records'][day]=dict(input=p.original['note']['input'],columns=len(p.f),tests=[])
        for f in F:
            r=experiment(p,f)
            out['records'][day]['tests'].append(r)
            print(day,f,[round(r['grid']['uniform']['full'][key]['nonlinear']['rms_error'],7) for key in 'ABCD'],flush=True)
    save(args.work/'full_band.json',out)


if __name__=='__main__':
    parser=ArgumentParser()
    for key in ['work','raw','root']:parser.add_argument('--'+key,type=Path,required=True)
    run(parser.parse_args())

