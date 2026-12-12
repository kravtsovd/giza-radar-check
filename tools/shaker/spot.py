"""Reconstruct published SPOT velocities with fixed candidate processing choices."""
# use plot abscissae for window placement. Neither marker y-values nor related fit results set transfer windows.
from spot_input import argparse, Path, read, dump, sha, HERE, np, config, digitize, meta
from scipy import fft
from itertools import product
from collections import OrderedDict

def pulses(arr,z,q,t,mode,band):
    N=q['count']
    duration=q['observing_time_s']
    if mode=='table':
        w=q['window_duration_s']/duration
    elif mode=='overlap':
        w=1/(N-(N-1)*q['overlap'])
    else:
        w=(duration-np.ptp(t))/duration
    if band=='occupied':
        n=2400;first=300
    elif band=='symmetric':
        n=2401;first=300
    else:
        n=3000;first=0
    width=int(np.rint(w*n))
    assert 1<width<n
    starts=first+np.rint(np.linspace(0,n-width,N)).astype(int)
    if z['pfa'][1]<0:starts=starts[::-1]
    spec=fft.fftshift(fft.fft(arr,axis=-1),axes=-1)
    W=q['patch_az_width_px']
    # Zero-padded IFFT of each segment, with only the five rows entering the 2D lag estimate.
    patches=[]
    for j in starts:
        segment=np.zeros_like(spec)
        segment[:,j:j+width]=spec[:,j:j+width]
        patches.append(fft.ifft(fft.ifftshift(segment,axes=-1),axis=-1)[:,1500-W//2:1501+W//2])
    return abs(np.stack(patches)),width

def shifts(patches,nref,metric):
    N,h,w=patches.shape
    H,W=(h,w) if metric=='circular' else (2*h-1,2*w-1)
    if metric=='linear_zero_mean':
        patches=patches-patches.mean(axis=(1,2),keepdims=True)
    a=fft.fft2(patches,s=(H,W),axes=(1,2))
    cross=a*a[nref][None].conj()
    raw=fft.ifft2(cross,axes=(1,2)).real
    # Find the integer maximum. The fine search evaluates the same 2D cross-correlation by its DFT in a local square.
    best=np.argmax(raw.reshape(N,-1),axis=1)
    y,x=np.unravel_index(best,(H,W))
    dy=(y+H//2)%H-H//2
    dx=(x+W//2)%W-W//2
    u=fft.fftfreq(H)
    v=fft.fftfreq(W)
    a=cross*np.exp(2j*np.pi*dy[:,None,None]*u[None,:,None])*np.exp(2j*np.pi*dx[:,None,None]*v[None,None,:])
    off=np.arange(-11,12)*.1
    row=np.exp(2j*np.pi*off[:,None]*u[None,:])
    col=np.exp(2j*np.pi*v[:,None]*off[None,:])
    ysub=np.einsum('ij,kjl->kil',row,a)
    local=np.einsum('kij,jl->kil',ysub,col).real
    p=np.argmax(local[:,1:-1,1:-1].reshape(N,-1),axis=1)
    iy,ix=np.unravel_index(p,(21,21))
    iy+=1;ix+=1
    pick=np.arange(N)
    l=local[pick,iy,ix-1]
    c=local[pick,iy,ix]
    r=local[pick,iy,ix+1]
    assert np.all(np.isfinite(c))
    # Also score one deterministic sub-step interpolation. It can be distinguished by the non-quantized printed marker levels.
    denominator=l+r-2*c
    sub=np.clip(np.divide(.5*(l-r),denominator,out=np.zeros(N),where=denominator<0),-.5,.5)
    delta=dx+off[ix]
    assert abs(delta[nref])<1.e-6
    return delta,delta+.1*sub

def infer(d,q,t):
    i=q['number']
    path=d/f'spot{i}.npy'
    summary=read(d/f'spot{i}_input.json')
    assert sha(path.read_bytes())==summary['hash']
    arr=np.load(path,allow_pickle=False).astype('complex128')
    z=meta((d/f't{i}.xml').read_bytes())
    pixel_mm_s=1000*z['Grid/Col/SS']*q['speed_km_s']/q['range_km']
    out=OrderedDict()
    bins={}
    for band,mode in product(('occupied','symmetric','padded'),('table','overlap','marker_span')):
        p,width=pulses(arr,z,q,t,mode,band)
        bins[band+'/'+mode]=width
        for ref,expo,metric in product(('lower','upper'),(1,2),('circular','linear','linear_zero_mean')):
            index=(len(p)-1)//2 if ref=='lower' else len(p)//2
            values=shifts(p**expo,index,metric)
            for precision,k in zip(('tenths','quadratic'),values):
                for sign in ('minus','plus'):
                    name='/'.join([band,mode,ref,'amplitude' if expo==1 else 'intensity',metric,precision,sign])
                    velocity=k*pixel_mm_s*(-1 if sign=='minus' else 1)
                    out[name]=velocity-velocity.mean()
    return out,dict(tick_step_s=np.diff(t).mean(),window_s_from_span=q['observing_time_s']-np.ptp(t),
        n=q['count'],metres_per_az_pixel=z['Grid/Col/SS'],mm_s_per_pixel=pixel_mm_s,
        first_and_last_marker_s=t[[0,-1]],positive_time_axis=bool(z['pfa'][1]>0),widths=bins,data_hash=summary['hash'])

def compare(predict,v):
    r=v-v.mean()
    v0=np.sqrt(np.mean(r**2))
    rms=np.sqrt(np.mean((predict-r)**2,axis=-1))
    sd=np.sqrt(np.mean(predict**2,axis=-1))
    cor=np.mean(predict*r,axis=-1)/(sd*v0)
    assert np.isfinite(cor).all()
    return dict(error=rms/v0,rmse_mm_s=rms,r=cor,rms_ratio=sd/v0)

def hard(p):
    rr=[u['r'] for u in p]
    e=[u['error'] for u in p]
    return dict(mean_normalized_rmse=np.mean(e),worst_normalized_rmse=max(e),worst_r=min(rr),
        success=bool(max(e)<=.1 and min(rr)>=.95),direction=bool(max(e)<=.75 and min(rr)>=.70))

def engine(d,pdf,mode):
    plan,settings,cases=config(d)
    lock=d/'spot_selection.json'
    days=plan['training'] if mode=='train' else plan['transfer']
    hashes={f:sha((HERE/f).read_bytes()) for f in ('spot.py','spot_input.py','spot_plan.json')}
    if mode=='transfer':
        marks=read(lock)
        assert marks['identities']==hashes
        selected=marks['selected']
        winner=marks['index']
        assert sha(lock.read_bytes())==read(d/'spot_seal.json')['sha256']
    all_metrics={}
    profiles={}
    for i in days:
        q=settings[i]
        t=digitize(pdf,q,time_only=True)
        lines,info=infer(d,q,t)
        if i==days[0]:
            order=list(lines)
        else:assert order==list(lines)
        preds=np.stack(list(lines.values()))
        tg,v=digitize(pdf,q)
        assert np.allclose(tg,t)
        scores=compare(preds,v)
        all_metrics[i]=scores
        profiles[i]=(preds,v,info)
        print('Compared test',i,len(v),'markers',flush=True)
    front=np.mean(np.stack([v['error'] for v in all_metrics.values()]),axis=0)
    if mode=='train':
        winner=int(front.argmin())
        selected=order[winner]
    assert order[winner]==selected
    trials={}
    for i,scores in all_metrics.items():
        preds,v,info=profiles[i]
        y=preds[winner]
        c=compare(y[::-1],v)
        trials[i]=dict(**{k:a[winner] for k,a in scores.items()},meta=info,
             marker_mean_mm_s=v.mean(),marker_rms_mm_s=np.sqrt(np.mean(v**2)),
             predicted=y,reverse_only_check=c,absolute_correlation=np.abs(scores['r'][winner]))
    result=dict(identities=hashes,selected=selected,index=winner,settings=len(order),tests=trials,judgment=hard(trials.values()))
    if mode=='train':
        if lock.exists():
            assert read(lock)['selected']==selected
            return
        dump(lock,result)
        dump(d/'spot_seal.json',dict(sha256=sha(lock.read_bytes()),chosen=selected))
    else:
        result.update(training_sha256=sha(lock.read_bytes()))
        dump(d/'spot_transfer.json',result)
    dump(d/('spot_'+mode+'_detail.json'),dict(order=order,results=all_metrics,averages=front))
    print(selected,hard(trials.values()))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--pdf',type=Path,required=True)
    p.add_argument('--mode',choices=('train','transfer'),required=True)
    a=p.parse_args()
    engine(a.folder,a.pdf,a.mode)

