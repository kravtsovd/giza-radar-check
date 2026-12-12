"""Independent two-sided harmonic fit for the X50 study.

If y = u exp(i theta) + v exp(-i theta), the ellipse has radii
|u|+|v| and abs(|u|-|v|). This avoids fitting two real regressions and
performing a singular-value decomposition at every window.
"""
from x50 import np, ndimage, DESIGN, Z, Path
from scipy import stats
import json

def geometric_median(x):
    y=x.mean(axis=-2)
    for _ in range(100):
        norm = np.linalg.norm(x-y[...,None,:],axis=-1)
        inverse = 1./np.maximum(1.e-12,norm)
        y = (x*inverse[...,None]).sum(axis=-2)/inverse.sum(axis=-1)[...,None]
    return y

def reference(raw,mode='median'):
    refs = raw[-20:,:,:2].reshape(2,10,raw.shape[1],2).transpose(0,2,1,3)
    if mode=='none': return np.zeros((raw.shape[1],2))
    if mode=='mean': return refs.mean(axis=(0,2))
    return geometric_median(refs).mean(axis=0)

def correct(archive,mode='median',fixed=None,component='both'):
    t = archive['raw']
    refs = reference(t,mode) if fixed is None else fixed
    delta = (t[:-20,:,:2]-refs)*archive['spacing']
    if component=='range': delta[:,:,0]=0
    if component=='azimuth': delta[:,:,1]=0
    return delta[:,:,0]+1j*delta[:,:,1]

def rolling(x,w):
    s = np.cumsum(x,axis=-1)
    out = s[...,w-1:].copy()
    out[...,1:] -= s[...,:-w]
    return out

def fits(y,phase,w):
    # Solve the 2x2 Hermitian system using sliding complex sums.
    h = np.exp(1j*phase)
    g = rolling(h*h,w)
    gbar = g.conj()
    p = rolling(y*h.conj(),w)
    q = rolling(y*h,w)
    det = w*w-np.square(abs(g))
    if not (det>1.e-9*w*w).all():raise ValueError('rank deficient sine/cosine pair')
    u = (w*p-gbar*q)/det
    v = (w*q-g*p)/det
    energy = rolling(abs(y)**2,w)
    sst = energy-abs(rolling(y,w))**2/w
    error = np.maximum(0.,energy-(u.conj()*p+v.conj()*q).real)
    ratio = np.divide(abs(abs(u)-abs(v)),abs(u)+abs(v),out=np.zeros_like(det),where=(abs(u)+abs(v))>0)
    score = 1 - ((2*w-1)/(2*w-5))*np.divide(error,sst,out=np.full_like(error,2.),where=sst>0)
    return score,ratio

def direct(y,phase,w,start):
    # Explicit real least squares checks signs, axis ratio and centering.
    t = phase[start:start+w]
    d = np.column_stack((np.cos(t),np.sin(t)))
    v = np.column_stack((y.real,y.imag))[start:start+w]
    c = np.linalg.lstsq(d,v,rcond=None)[0]
    err = np.linalg.norm(v-np.einsum('ij,jk->ik',d,c))**2
    fit = 1 - err/np.linalg.norm(v-v.mean(axis=0))**2*(2*w-1)/(2*w-5)
    radii = np.linalg.svd(c,compute_uv=False)
    return fit,radii[1]/radii[0]

def equivalent(z,boundary):
    return z+(3124/1426-1)*np.minimum(boundary,z)

def support(m,p):
    if p==1:return m
    return m*ndimage.binary_opening(m>0,structure=np.ones((p,1),bool))

def focus(y,s,dt,w=1300,z=Z,boundary=0.,ratios=(0.1,0.3),positions=(5,10),check=False,
          steps=1.,lambda_m=.0807,track=1):
    if len(y)!=len(s):raise ValueError('one scale per position')
    angles = (np.arange(y.shape[1])-(y.shape[1]-1)/2)*steps * (2*np.pi*dt*.0807/lambda_m)
    depth = equivalent(z,boundary)
    m = {'open':np.empty((len(y),len(z)),np.float32)}
    for r in ratios:m[f'b{r:g}']=np.empty_like(m['open'])
    checks=[]
    for i,signal in enumerate(y):
        phi = np.outer(depth/s[i],angles)
        scores,rat = fits(signal,phi,w)
        if check and i in [0,29,120,141,148]:
            for j,k in [(0,0),(len(z)//4,12),(len(z)-1,scores.shape[-1]-1)]:
                k = min(k,scores.shape[-1]-1)
                real = direct(signal,phi[j],w,k)
                err = max(abs(real[0]-scores[j,k]),abs(real[1]-rat[j,k]))
                checks.append(float(err))
                assert err < 1.e-7
        m['open'][i] = np.maximum(scores.max(axis=1),0)
        for r in ratios:
            valid = (rat>r)&(scores>0)
            if track>1:
                valid = ndimage.binary_opening(valid,structure=np.ones((1,track),bool))
            m[f'b{r:g}'][i] = np.max(scores,axis=1,where=valid,initial=0)
    for r in ratios:
        key=f'b{r:g}'
        for p in positions:m[f'{key}_p{p}']=support(m[key],p)
    return m,checks

def norm(m):
    return (stats.rankdata(m,axis=0)-.5)/len(m)

def compare(series,index):
    return dict(at_target=float(series[index]),n_equal_or_above=int(np.count_nonzero(series>=series[index])-1),
                out_of=len(series)-1,best_start=int(np.argmax(series)),best=float(max(series)))

def stripe(m,start=131,p=13,z=Z,minz=0,maxz=35):
    return compare(np.convolve(m[:,(z>=minz)&(z<=maxz)].astype(float).sum(axis=1),
                               np.ones(p),mode='valid'),start)

def outline(m,which='A',z=Z):
    rectangles=DESIGN['benchmark'][which]
    base=min(x[0] for x in rectangles)
    width=max(x[1] for x in rectangles)-base+1
    dp = np.arange(len(m)-width+1)-base
    shifts = np.arange(-5.,115.01,.5)
    shifts = np.r_[0.,shifts[abs(shifts)>=3]]
    levels=[]
    for a,b,top,bottom in rectangles:
        idx = np.flatnonzero((z>=top)&(z<=bottom))
        dz = np.rint(shifts/.5).astype(int)
        lookup = idx[None,:]+dz[:,None]
        assert lookup.min()>=0 and lookup.max()<len(z)
        # Average raw cells in a fixed order so ties survive tiny shifts.
        values = m[:,lookup].mean(axis=-1)
        vals = np.stack([values[a+i:b+i+1].mean(axis=0) for i in dp])
        levels.append(vals)
    score = np.mean(levels,axis=0)
    def rank(s):
        return dict(score=float(s[0]),n_equal_or_above=int((s[1:]>=s[0]).sum()),
                    ties=int((s[1:]==s[0]).sum()),out_of=len(s)-1,best_shift_m=float(shifts[np.argmax(s)]),
                    best_score=float(max(s)))
    fixed=score[base]
    return {'levels':[float(a[base,0]) for a in levels],'depth':rank(fixed),
            'free_depth':rank(score.max(axis=0)),'position':compare(score[:,0],base),
            'other_hits':int(((score[:,1:]>=score[:,:1]).sum(axis=1)<=5).sum())}

def metrics(m,full=True):
    nm=norm(m)
    record=dict(coverage=float(np.mean(m>0)),mass=float(np.sum(m,dtype=float)),
                window=stripe(nm),raw_window=stripe(m),A=outline(nm))
    if full:
        record.update(B=outline(nm,'B'),C=outline(nm,'C'),raw_A=outline(m))
    record['pass_joint']=(record['A']['depth']['n_equal_or_above']<=5 and record['window']['n_equal_or_above']<=6)
    return record

def side_test(x,L,detail):
    rank = lambda a:stats.rankdata(a.ravel())
    y=rank(x[:,Z>=8.])
    y-=y.mean()
    size=np.linalg.norm(y)
    def rho(v):
        u=rank(v[:,Z>=8.])
        u-=u.mean()
        return float(np.sum(y*u)/(size*np.linalg.norm(u))) if size>0 else 0.
    nominal = rho(L[5])
    output = {'rho':nominal}
    if detail:
        rhos=[rho(a) for a in L]
        shifted=[rho(np.roll(L[5],s,axis=0)) for s in range(8,142)]
        output.update(rho_by_scale_05_to_20=rhos,peak_scale=(5+int(np.argmax(rhos)))/10,
                      shifted_equal_or_above=int((np.asarray(shifted)>=nominal).sum()),shifts=len(shifted))
    return output

def infer(source,dest,mode='median',fixed=None,boundary=0.,metadata=False,order='normal',
          width=1300,component='both',full=True,check=True):
    with np.load(source,allow_pickle=False) as f:
        y = correct(f,mode,fixed,component)
        if order=='shuffle': y=y[:,np.random.default_rng(1901).permutation(y.shape[1])]
        s,delta,L = f['s'],float(f['true_dt' if metadata else 'delta']),f['L']
        result={'tracking':json.loads(str(f['tracking'])),'product':json.loads(str(f['qa']))}
    m,checks = focus(y,s,delta,width,boundary=boundary,check=check,lambda_m=.0807481657 if metadata else .0807)
    result['direct_OLS_max_error']=max(checks) if checks else None
    result['maps']={}
    for k,x in m.items():
        if not (k in ('open','b0.3_p5','b0.3_p10') or full):continue
        out=metrics(x,full=full)
        out['side']=side_test(x,L,detail=full and k in ('open','b0.3_p10')) if width==1300 else None
        result['maps'][k]=out
    np.savez_compressed(dest.with_suffix('.npz'),**m)
    dest.with_suffix('.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    print(dest.stem,[(k,r['A']['depth']['n_equal_or_above'],r['window']['n_equal_or_above'],
                      round(r['side']['rho'],3) if r.get('side') else None)
                     for k,r in result['maps'].items() if k in ('open','b0.3_p5','b0.3_p10')],flush=True)
    return result

