"""Predict outer range frequencies without refitting. Sources and decisions are specified in rf_plan.json."""
from rf_models import TAU,OFFSET,PHASE,BETA,MODELS,SIGNS,np,jv

N=np.arange(-15,16)
RECON=np.exp(-1j*np.outer(N,PHASE))

def multiply(a,b):
    # Apple Accelerate can leave IEEE flags from internal operations. Reject every nonfinite result and compare selected calculations directly.
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        out=np.matmul(a,b)
    assert np.isfinite(out).all()
    return out

def demodulate(y,p):
    t=p['slices']['train']
    C=np.exp(1j*TAU*np.outer(OFFSET,p['u']))
    D=np.exp(1j*TAU*np.outer(p['v'],OFFSET))
    dot=multiply(multiply(C[:,t],y[:,t]),D)
    shape=dot.shape
    i,j=np.unravel_index(np.argmax(abs(dot).reshape(len(y),-1),axis=1),shape[1:])
    phase=C[i,:,None]*D.T[j,None,:]
    z=y*phase
    e=abs(z[:,t].sum(axis=(1,2))-dot[np.arange(len(z)),i,j])
    assert np.max(e/np.linalg.norm(z[:,t],axis=(1,2)))<1.e-10
    return z,np.array([OFFSET[i],OFFSET[j]]).T

def bank(p):
    # separate the Jacobi-Anger sum over azimuth from the amplitude weights over range. No estimated edge phase enters training.
    out={}
    for name,(phase,b) in p['models'].items():
        W=np.exp(-1j*N[None,None,:]*phase[:,:,None])
        A=jv(N[:,None,None],b[None,:,None]*BETA[None,None,:])
        out[name]=(W,A)
    return out

def project(z,templates,part,sel):
    W,A=templates
    # For each range row and each trial chip, first project onto signed harmonics of the azimuth clock.
    u=multiply(z[:,sel].transpose(1,0,2).copy(),W[sel])
    harm=multiply(u.transpose(2,1,0).copy(),A[:,sel].astype(complex))
    return multiply(harm.transpose(1,2,0).copy(),RECON)

def packed(y):
    return [float(y.real),float(y.imag)]

def stored(beta,phase,gain,dots,scores):
    return [float(beta),float(phase),*packed(gain),
            *[float(scores[k]) for k in ('train',*SIGNS,'pooled')],
            *[z for k in SIGNS for z in packed(dots[k])]]

def readout(z,p,kernels):
    count={k:int(sel.sum())*z.shape[2] for k,sel in p['slices'].items()}
    energy={k:(abs(z[:,sel])**2).sum(axis=(1,2)) for k,sel in p['slices'].items()}
    allrows=[{} for _ in z]
    for label in MODELS:
        if label=='point':
            dots={k:z[:,sel].sum(axis=(1,2)) for k,sel in p['slices'].items()}
            beta=phase=np.zeros(len(z))
        else:
            t=project(z,kernels[label],'train',p['slices']['train'])
            i,j=np.unravel_index(abs(t).reshape(len(z),-1).argmax(1),t.shape[1:])
            beta=BETA[i]
            phase=5*j
            subset=np.arange(len(z)),i,j
            dots={'train':t[subset]}
            for k in SIGNS:
                dots[k]=project(z,kernels[label],k,p['slices'][k])[subset]
        gain=dots['train']/count['train']
        reduction={k:2*(dots[k]*gain.conj()).real-count[k]*abs(gain)**2 for k in count}
        scores={k:reduction[k]/energy[k] for k in count}
        scores['pooled']=(reduction['low']+reduction['high'])/(energy['low']+energy['high'])
        for j,res in enumerate(allrows):
            res[label]=stored(beta[j],phase[j],gain[j],
                    {k:v[j] for k,v in dots.items()},{k:v[j] for k,v in scores.items()})
    return allrows,np.stack(list(energy.values()),axis=1),list(count.values())

def independent(z,p,result,all_phases=False):
    largest=0.
    for name,b in result.items():
        base=complex(*b[2:4])
        if name=='point':
            h=np.ones_like(z)
        else:
            theta,aspect=p['models'][name]
            h=np.exp(1j*b[0]*aspect[:,None]*np.sin(theta+np.deg2rad(b[1])))
        tr=p['slices']['train']
        a=np.vdot(h[tr],z[tr])/h[tr].size
        assert abs(base-a)<=1.e-10*np.linalg.norm(z[tr])/np.sqrt(z[tr].size)
        residual=abs(z-h*a)**2
        windows=list(p['slices'].values())
        for q,mask in enumerate([*windows,windows[1]|windows[2]]):
            score=1-residual[mask].sum()/(abs(z[mask])**2).sum()
            largest=max(largest,abs(score-b[q+4]))
        if all_phases and name=='motion':
            best=0.
            for height in BETA:
                for phase in PHASE:
                    h=np.exp(1j*height*aspect[tr,None]*np.sin(theta[tr]+phase))
                    best=max(best,abs(np.vdot(h,z[tr]))/h.size)
            assert abs(best-abs(a))<=1.e-10*np.linalg.norm(z[tr])/np.sqrt(z[tr].size)
    assert largest<1.e-10
    return float(largest)

def rate(result):
    rivals=sorted(MODELS[:-1],key=lambda k:-result[k][7])
    delta=result['motion'][7]-result[rivals[0]][7]
    margins=[min(result['motion'][j]-result[k][j] for k in MODELS[:3]) for j in (5,6)]
    return dict(score=delta,alternative=rivals[0],edge_margins=margins,call=delta>0 and min(margins)>0)

def ranking(entries):
    k=sum(o['score']<entries[0]['score'] for o in entries[1:])
    assert len(entries)==33
    return dict(rank=k,score=entries[0]['score'],passes=bool(entries[0]['call'] and k>=31))

def score(y,p,kernels,meta,full_check=False):
    z,offset=demodulate(y,p)
    results,energy,samples=readout(z,p,kernels)
    assert len(results)==len(meta)
    error=independent(z[0],p,results[0],full_check)
    records=[dict(site,offset_rc=offset[j].tolist(),energy=energy[j].tolist(),models=r,**rate(r)) for j,(site,r) in enumerate(zip(meta,results))]
    return records,samples,error

