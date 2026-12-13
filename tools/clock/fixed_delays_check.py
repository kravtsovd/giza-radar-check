"""Independent waveform and fit check for the fixed-delay counterexample.
https://github.com/kravtsovd/giza-radar-check/issues/7#issuecomment-7669724179
Use the two halves as flat arrays, without the block moment implementation.
"""
from finite import (C,F,K,Pulse,Z,Path,ArgumentParser,np,filehash,read,ROOT,save,DAYS,PLAN,
                    CENTERS,INJECT_PHASE,OFF,cache,get_series)
from scipy.interpolate import CubicSpline



def centered(v,indices):
    out=v.copy()
    for j,k in zip(indices[:-1],indices[1:]):out[j:k]-=v[j:k].mean(axis=0)
    return out


def alternative(p,scale,n,angle):
    # Independent integral by shifted sinc functions. The range-ramp convention is exp(-i 4 pi f r / c).
    offset=C*n/(2*p.slope)
    carrier=np.pi*p.fc*.0002/C
    result=np.zeros((len(scale),2),complex)+1.
    for i in (1,-1):
        r=-i*offset
        b=i*carrier*np.exp(1j*(i*angle-np.pi*n*n/p.slope)+4j*np.pi*p.fc*r/C)
        width=p.width/scale
        u=2*width*r/C
        window=np.sinc(u)+.5*(np.sinc(u-1)+np.sinc(u+1))
        result+=b[:,None]*window[:,None]*np.exp(-4j*np.pi*(p.rf[None,:]/scale[:,None])*r/C)
    return result


def check(p,z,fields,slot,item):
    site=CENTERS[slot]
    hz=item['hz']
    t=p.t
    pos=p.xyz[site]
    shift=(np.sqrt(((p.tx-pos)**2).sum(axis=1))-p.carrierpath)/C+p.ref
    index=len(OFF)*list(F).index(hz)
    angle=2*np.pi*hz*(t+shift)
    phase=np.exp(1j*angle)
    curve=alternative(p,p.scale,hz,angle+INJECT_PHASE)
    blocks=np.r_[0,np.flatnonzero(np.diff(np.floor(t/.25)))+1,len(t)]
    cut=blocks[np.argmin(abs(t[blocks[:-1]]-t[-1]/2))]
    groups={}
    for j in range(2):
        kernel=CubicSpline(p.grid,fields[j,0,:,2*index:2*index+2],axis=0)(p.scale)
        a=kernel[:,0]*phase
        b=kernel[:,1]*phase.conj()
        design=np.column_stack((.5j*(a+b),.5*(a-b)))
        design=centered(design,blocks)
        real=z[j][:,site].astype(complex)
        v=item['fraction']*float(np.median(abs(z[j][:,site])))*np.exp(1j*np.pi*item['phase_deg']/180)
        y=real+v*curve[:,j]
        center=centered(y,blocks)
        for h,sl in enumerate([slice(0,cut),slice(cut,len(t))]):
            reference=y[sl].mean()
            Y=center[sl]
            X=reference*design[sl]
            q=np.linalg.lstsq(np.vstack([X.real,X.imag]),np.hstack([Y.real,Y.imag]),rcond=None)[0]
            groups[j,h]=(X,Y,q)
    values=[]
    for key,(X,Y,Q) in sorted(groups.items()):
        B,W,_=groups[1-key[0],1-key[1]]
        residue=W-Q[0]*B[:,0]-Q[1]*B[:,1]
        values.append(1.-np.sum(abs(residue)**2)/np.sum(abs(W)**2))
    err=abs(np.asarray(values)-item['pair_gains']).max()
    return dict(label=item['site'],hz=hz,angle=item['phase_deg'],fraction=item['fraction'],direct=values,error=err)


def run(args):
    src=args.work/'fixed_delays.json'
    comparisons=read(src)
    out=dict(data=filehash(src),code=filehash(Path(__file__)),records=[])
    for day in DAYS:
        p=Pulse(args,day)
        t,s,_=get_series(args.work,day,'vacuum',{})
        assert np.array_equal(t,p.t)
        z=[d[0] for d in s[1:]]
        fields=np.load(cache(args.work,day),mmap_mode='r',allow_pickle=False)
        rows=comparisons['dates'][day]['records']
        use=sorted(set([0,127,213,335,421,575]+[i for i,d in enumerate(rows) if d['moving']!=d['two_delays']]))
        for i in use:
            item=rows[i]
            result=check(p,z,fields,PLAN['sites'].index(item['site']),item)
            print(day,i,result['error'],flush=True)
            out['records'].append(dict(day=day,index=i,**result))
    out['max_error']=max(r['error'] for r in out['records'])
    assert out['max_error']<1.e-7
    save(args.work/'fixed_delays_check.json',out)


if __name__=='__main__':
    parser=ArgumentParser()
    for key in ['work','raw','root']:parser.add_argument('--'+key,type=Path,required=True)
    run(parser.parse_args())

