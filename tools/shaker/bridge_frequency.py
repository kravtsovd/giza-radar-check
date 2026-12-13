"""Compare changes in the phase spectrum with range frequency and time sampling.
https://github.com/kravtsovd/giza-radar-check/issues/18#issuecomment-7666266677
"""
from bridge_pair import (np,Path,argparse,read,dump,sha,pairs,PAIR,BANDS,TIMES,NGAPS)
from bridge_modes import FREQS,phasors,signed
from bridge_primary import harmonic


def activation(u,t,kr):
    intensity=abs(u)**2
    angle=np.angle(u[...,1:]*np.conj(u[...,:-1]))
    v=-1000*angle/(2*np.pi*kr*np.diff(t))
    return dict(phase=(v,(t[1:]+t[:-1])*.5),intensity=(intensity,t))


def group_score(a,t,rate):
    freq=np.arange(1800,3101 if rate==10 else 2496,5)/1000
    x=a.reshape(-1,a.shape[-2],len(t))
    grid=np.concatenate([harmonic(x[i:i+25],t,freq) for i in range(0,len(x),25)])
    g=np.median(grid,axis=0)
    which=g.argmax(axis=1)
    vals=g.max(axis=1)
    search=(freq>=1.95-1.e-7)&(freq<=2.55+1.e-7)
    fbest=freq[search][g[0,search].argmax()]
    def peak(v):
        i=v.argmax()
        return [float(freq[i]),float(v[i])]
    by_line=[peak(np.median(grid[i::2,0],axis=0)) for i in range(2)]
    measured={str(h):float(g[0,np.argmin(abs(freq-h))]) for h in [2.215,2.26,2.74] if h<rate/2}
    return dict(rate=rate,grid=freq,group=g[0],maxima=vals,peaks=freq[which],line_maxima=by_line,
                top=peak(g[0]),local=fbest,at=measured,wins=[int((v<vals[0]).sum()) for v in np.split(vals[1:],2)])


def local_angle(a,t,ka,dy,gap):
    # the two real columns let each pixel have one phase and scale, never a changing frequency.
    def score(ph):
        x=a[:,:,0]-a[:,:,0].mean(axis=-1,keepdims=True)
        design=np.stack([np.cos(ph),np.sin(ph)],axis=-1)
        design-=design.mean(axis=-2,keepdims=True)
        q,r=np.linalg.qr(design)
        assert abs(r[...,0,0]).min()>.01 and abs(r[...,1,1]).min()>.01
        u=np.einsum('abi,aij->abj',x,q)
        z=np.sum(u*u,axis=-1)/np.sum(x*x,axis=-1)
        return dict(median=np.median(z),by_line=np.median(z,axis=0),mean=np.mean(z))
    times=ka if len(ka)==len(t) else (ka[1:]+ka[:-1])*.5
    assert len(times)==len(t)
    par=2*np.pi*dy*times
    return dict(own_gap=score(gap[:,None]*par),nominal_gap=score(np.broadcast_to(21*par,(len(gap),len(t)))),
        fixed_ground=score(np.broadcast_to(2*np.pi*t*2.215,(len(gap),len(t)))))


def dispersion(bands,expected):
    f=np.array([v['local'] for v in bands])[1:]
    pred=np.asarray(expected)[1:]
    errors={name:float(np.mean((f-a)**2)**.5) for name,a in [('beat',pred),('mode',2.215),('constant',f.mean())]}
    return dict(predicted=pred,measured=f,delta_hz=f[-1]-f[0],rms_hz=errors,
            passes=bool(f[-1]-f[0]>=.060-1.e-10 and errors['beat']<min(errors['mode'],errors['constant'])))


def nine(d,y,t):
    row=read(d/'bridge_modes.json')
    x=np.asarray(row['stations'])
    v=np.array([0,20.4,42.1,64.,85.9,107.6,128])
    template=np.interp(x,v,[0,1,-1,1,-1,1,0])
    u=phasors(y,t,np.array([2.215]))
    a=signed(u,template)[:,0]
    return dict(value=float(a[0]),wins=[int((v<a[0]).sum()) for v in np.split(a[1:],2)],
                median=float(np.median(a[1:])))


def run(d):
    header,s,u,h=pairs(d)
    gap=s[:,1,0,1]-s[:,0,0,1]
    assert np.all(gap>0)
    out=dict(protocol=sha(PAIR.read_bytes()),inputs=sha((d/'bridge_split.json').read_bytes()),
       observed_gap_px=np.quantile(gap,[0,.1,.5,.9,1]),bands={},dispersion={})
    f=header['predicted_21']
    for k,name in enumerate(BANDS):
        m={}
        for id,(a,t) in activation(u[k],TIMES,header['radial']).items():
            g=group_score(a,t,10)
            g['angle_test']=local_angle(a,t,np.array(header['ky'][k]),header['step'],gap)
            if k==0 and id=='phase':
                out['mode9']=nine(d,a,t)
            print(name,id,g['top'],g['local'],g['at'],g['wins'],flush=True)
            m[id]=g
        out['bands'][name]=m
    for id in ('phase','intensity'):
        out['dispersion'][id]=dispersion([r[id] for r in out['bands'].values()],f)
        print('dispersion',id,out['dispersion'][id],flush=True)
    out['coarse']={}
    for id,(a,t) in activation(u[0,...,::2],TIMES[::2],header['radial']).items():
        out['coarse'][id]=group_score(a,t,5)
    dump(d/'bridge_frequency.json',out)
    print('receipt',sha((d/'bridge_frequency.json').read_bytes()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    q=p.parse_args()
    run(q.folder)

