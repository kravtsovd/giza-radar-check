"""Use held range frequencies to test physically constrained motion templates.

See echo2_plan.json and echo_plan.json. Comparators fit subpixel position,
overall gain and, when applicable, one phase on the central band only.
"""
# Fourier coefficients of static points sharing a range have a common radial phase factor. A slanted clock breaks that separability.
from echo import TAU, PHASE, NUISANCE, layout, meta, Path, HERE, sha, read, dump, np, argparse, jv, fft, tukey
CHIPS=[(33,129),(17,129),(65,129),(65,257)]
MODELS=('point','comb','center','full')

def sites(x,target,z):
    scale=np.array([z['Grid/Row/SS'],z['Grid/Col/SS']])
    candidates=np.abs(x).astype(float)
    dy,dx=np.indices(x.shape)
    candidates[(dy<32)|(dx<128)|(dy>=x.shape[0]-32)|(dx>=x.shape[1]-128)]=-np.inf
    def exclude(p,r):
        candidates[(((dy-p[0])*scale[0])**2+((dx-p[1])*scale[1])**2)<r**2]=-np.inf
    exclude(target,32.)
    centers=[target]
    for _ in range(32):
        seen=np.unravel_index(candidates.argmax(),candidates.shape)
        assert np.isfinite(candidates[seen])
        centers.append(np.array(seen))
        exclude(seen,16.)
    return np.array(centers)

def plane(z,g,nr,na):
    pfa_lo,pfa_hi=g['lo']-g['kr'],g['hi']-g['kr']
    def axis(n,step,lo,hi):
        u=fft.fftshift(fft.fftfreq(n,step))
        low=max(-.5/step,lo)
        high=min(.5/step,hi)
        pad=.035*(high-low)
        return u,(u>low+pad)&(u<high-pad)
    r,keep_r=axis(nr,z['Grid/Row/SS'],pfa_lo,pfa_hi)
    a,keep_a=axis(na,z['Grid/Col/SS'],g['start'],g['end'])
    q=r[keep_r]+g['kr']
    slopes=a[None,:]/q[:,None]
    keep_a&=((slopes>=g['slope'][0])&(slopes<=g['slope'][-1])).all(axis=0)
    R,A=np.meshgrid(r[keep_r],a[keep_a],indexing='ij')
    centered=np.abs(r[keep_r])<=.25*(pfa_hi-pfa_lo)
    outer=~centered
    guards=[np.flatnonzero(centered)[0]-1,np.flatnonzero(centered)[-1]+1]
    outer[guards]=False
    assert not np.any(outer&centered)
    assert min((outer&(r[keep_r]<0)).sum(),(outer&(r[keep_r]>0)).sum())>0
    t=np.interp(A/(R+g['kr']),g['slope'],g['t'])-g['mid']
    t0=np.interp(A/g['kr'],g['slope'],g['t'])-g['mid']
    C=np.exp(-1j*TAU*np.outer(NUISANCE*z['Grid/Row/SS'],r[keep_r]))
    D=np.exp(-1j*TAU*np.outer(a[keep_a],NUISANCE*z['Grid/Col/SS']))
    mask=np.ix_(keep_r,keep_a)
    return dict(R=R,A=A,center=centered,outer=outer,mask=mask,t=t,t0=t0,C=C,D=D,
                dims=(nr,na),counts=[R.shape[1],centered.sum(),outer.sum(),len(guards)])

def template(g,p,f,name):
    R,A=p['R'],p['A']
    if name=='point':return np.ones((1,*R.shape),complex)
    tau={'comb':A*g['gradient'],'center':p['t0'],'full':p['t']}[name]
    phi=TAU*f*tau[None,:,:]+PHASE[:,None,None]
    eta=-TAU*g['a']*(g['kr']+(R if name=='full' else 0.))
    return np.exp(1j*eta*np.sin(phi))

def spectra(x,pts,p):
    nr,na=p['dims']
    w=tukey(nr,.33)[:,None]*tukey(na,.33)[None,:]
    blocks=np.stack([x[r-nr//2:r+nr//2+1,c-na//2:c+na//2+1] for r,c in pts])
    z=fft.fftshift(fft.fft2(fft.ifftshift(blocks*w,axes=(-2,-1)),workers=1),axes=(-2,-1))
    return z[(slice(None),*p['mask'])]

def fit(y,p,h,check=False):
    C,D=p['C'],p['D']
    train=p['center']
    outer=p['outer']
    train_data=y[train]
    U=train_data[None]*h[:,train].conj()
    with np.errstate(all='ignore'):
        dot=(C[:,train].conj()@U)@D.conj()
    assert np.isfinite(dot).all()
    # Unit phasors imply constant template energy at every candidate.
    phi,j,k=np.unravel_index(np.argmax(abs(dot)),dot.shape)
    wave=h[phi]*C[j,:,None]*D[None,:,k]
    coef=dot[phi,j,k]/train_data.size
    if check:
        independent=np.linalg.lstsq(wave[train].reshape(-1,1),train_data.ravel(),rcond=None)[0][0]
        assert abs(independent-coef)<1.e-10*abs(coef)
    residual=y-coef*wave
    def error(sub):
        return float(np.linalg.norm(residual[sub])/np.linalg.norm(y[sub]))
    negative=p['R'][:,0]<0
    return dict(error=error(outer),negative=error(outer&negative),positive=error(outer&~negative),
                training=error(train),offset_rc=[NUISANCE[j],NUISANCE[k]],phase_deg=phi*5 if len(h)>1 else None,
                gain=[coef.real,coef.imag])

def resolution(x,z,points,g,size,main):
    p=plane(z,g,*size)
    y=spectra(x,points if main else points[:1],p)
    blocks={i:{} for i in (2,1,3)}
    others=[{} for _ in range(len(y)-1)]
    for f,models in [(2,MODELS),(1,('full',)),(3,('full',))]:
        for name in models:
            h=template(g,p,f,name)
            if name=='comb':
                n=np.arange(-20,21)
                delta=-f*g['gradient']*n
                c=jv(n,-TAU*g['kr']*g['a'])
                check=np.exp(1j*np.outer(PHASE,n))*c
                with np.errstate(all='ignore'):
                    fixed=check@np.exp(-1j*TAU*np.outer(delta,p['A'][0]))
                mismatch=np.max(abs(fixed[:,None,:]-h))
                assert mismatch<1.e-12
            blocks[f][name]=fit(y[0],p,h,True)
            if main and f==2:
                for obs,d in zip(y[1:],others):d[name]=fit(obs,p,h)
    def gain(a):return a['center']['error']**2-a['full']['error']**2
    scores=blocks[2]
    delta=gain(scores)
    wins=all(scores['full']['error']<r['error'] for r in
             (scores['point'],scores['comb'],scores['center'],blocks[1]['full'],blocks[3]['full']))
    row=dict(shape=size,kept_az_train_rg_test_rg_guard_rg=p['counts'],identity_max_change=mismatch,
             trials=blocks,improvement=delta,beats_competitors=wins)
    if main:
        rank=sum(gain(u)<delta for u in others)
        row.update(neighbors=others,rank=rank,pass_check=wins and rank>=31)
    return row

def compute(d,q,source):
    i=q['trial']
    metadata=read(d/f't{i}.json')
    raw=d/f't{i}.npy'
    xml=(d/f't{i}.xml').read_bytes()
    assert sha(raw.read_bytes())==metadata['chip_sha256'] and sha(xml)==source['xml_sha256']
    z=meta(xml)
    g=layout(z,q)
    image=np.load(raw,allow_pickle=False)
    target=np.array(source['candidate_row_col'])-np.array(metadata['origin'])
    positions=sites(image,target,z)
    pixel=read(d/f'spot{i}_input.json')['core']
    assert (positions[0]+np.array(metadata['origin'])).tolist()==pixel
    out=[resolution(image,z,positions,g,size,idx==0) for idx,size in enumerate(CHIPS)]
    r=out[0]
    print('Glasgow',i,r['rank'],r['pass_check'],r['improvement'],[round(k['error'],4) for k in r['trials'][2].values()],flush=True)
    return dict(positions_rc=positions+metadata['origin'],amplitudes=abs(image[tuple(positions.T)]),
                chip_sha256=metadata['chip_sha256'],results=out,comparison_pass=r['pass_check'])

def run(d):
    digest,name=(HERE/'echo2_plan.sha256').read_text().split()
    assert sha((HERE/name).read_bytes())==digest
    plan=read(HERE/name)
    assert plan['lock_source']==sha((d/'echo_result.json').read_bytes())
    sources={v['test']:v for v in read(HERE/'sources.json')['scenes']}
    results={q['trial']:compute(d,q,sources[q['trial']]) for q in read(HERE/'echo_plan.json')['tests']}
    report=dict(plan_sha256=digest,one_row=plan['lock_source'],implementation_sha256=sha(Path(__file__).read_bytes()),
                results=results,passes=all(u['comparison_pass'] for u in results.values()))
    dump(d/'echo2_result.json',report)
    print(sha((d/'echo2_result.json').read_bytes()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True)
    run(p.parse_args().folder)

