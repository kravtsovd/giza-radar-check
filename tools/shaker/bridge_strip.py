"""Do the other 222 bridge rows prefer the same tone? No lag or frequency tuning.
Protocol https://github.com/kravtsovd/giza-radar-check/issues/18#issuecomment-7666105499
"""
from bridge_primary import (np,Path,argparse,read,dump,sha,source,selected_rows,spec,schedule,extract,
                            lag,timing,relative,read_curves,FREQUENCY,FREQS,harmonic)
from bridge_signal import HERE
from scipy import fft

PLAN=HERE/'bridge_transect_plan.json'
METHOD=read(PLAN)


def inputs(d):
    with np.load(d/'spatial.npz',allow_pickle=False) as a:
        digest=sha(b''.join(a[k].astype('<i4').tobytes() for k in ('paper_rows','visible','other')))
        assert digest==METHOD['addresses']
        pts=np.concatenate([a['visible'],a['other']],axis=2)
        assert pts.shape==(222,2,65,2)
        return pts


def gather(z,points,st,w):
    # shift each window to baseband for sparse extraction, then restore its phase.
    n=z.shape[1]
    rows=np.unique(points[:,0])
    ids=np.searchsorted(rows,points[:,0])
    full=selected_rows(z,rows,True)
    s=spec(full,'native',True)
    del full
    cols=points[:,1,None]+np.arange(-3,4)
    q=np.empty((len(points),len(st),7),np.complex128)
    for lower in range(0,len(rows),48):
        ix=np.where((ids>=lower)&(ids<lower+48))[0]
        idx=ids[ix,None]-lower
        cx=cols[ix]
        for j,l in enumerate(st):
            image=fft.ifft(s[lower:lower+48,l:l+w],n=n,axis=1)
            q[ix,j]=image[idx,cx]*np.exp(2j*np.pi/n*(l-n//2)*cx)
        print('read',min(lower+48,len(rows)),'/',len(rows),flush=True)
    chosen=np.unique(np.r_[np.arange(0,len(points),971),len(points)-1])
    test=extract(s,points[chosen],rows,'native',st,w)
    err=float(abs(q[chosen]-test).max()/abs(test).max())
    assert err<1.e-8
    return q,err


def read_motion(folder):
    pts=inputs(folder)
    z,info=source(folder)
    start,width=schedule(z.shape[1])
    p=pts.reshape(-1,2)
    u,err=gather(z,p,start,width)
    velocities=[]
    for i in range(0,len(p),450):
        dx=lag(u[i:i+450],'circular')[1]
        assert abs(dx[:,15]).max()<1.e-5
        velocities.append(relative(dx))
    velocity=np.concatenate(velocities).reshape(*pts.shape[:-1],len(start))
    phases=np.angle(u[:,1:,3]*np.conj(u[:,:-1,3])).reshape(*pts.shape[:-1],len(start)-1)
    t=timing(info,start,width,z.shape[1])['angular']
    v_phase=-1000*phases/(2*np.pi*info['Grid/Row/KCtr']*np.diff(t))
    cache=folder/'bridge_dense.npz'
    np.savez_compressed(cache,azimuth=velocity,phase=v_phase,seconds=t,error=err)
    print('direct error',err)


def location(fixed,grid,mask):
    share=np.median(fixed[mask],axis=0)
    typical=np.median(grid[mask],axis=0)
    top=typical.max(axis=1)
    maximum=FREQS[typical.argmax(axis=1)]
    near=(abs(FREQS[grid[mask].argmax(axis=2)]-FREQUENCY)<=1/7.5).sum(axis=0)
    data=dict(n=int(mask.sum()),fixed=float(share[0]),peak=float(top[0]),frequency=float(maximum[0]),
              near=int(near[0]),controls={})
    for j,k in enumerate(('translated','brightness')):
        sl=slice(1+j*32,33+j*32)
        data['controls'][k]=dict(wins=int((share[sl]<share[0]).sum()),
            median=float(np.median(share[sl])),best=float(share[sl].max()),
            peak_wins=int((top[sl]<top[0]).sum()),most_near=int(near[sl].max()))
    return data


def evaluate(v,t,split=False):
    y,k=np.indices(v.shape[:2])
    x=v.reshape(-1,v.shape[2],len(t))
    fixed=harmonic(x,t,[FREQUENCY])[:,:,0]
    grid=np.empty(fixed.shape+(len(FREQS),))
    for i in range(0,len(x),32):
        grid[i:i+32]=harmonic(x[i:i+32],t,FREQS)
    masks=dict(combined=y>=0,low_range=y<111,high_range=y>=111,first_line=k==0,second_line=k==1)
    groups={a:location(fixed,grid,m.ravel()) for a,m in masks.items()}
    results=groups['combined']
    requirement=[bool(abs(results['frequency']-FREQUENCY)<=1/7.5),
                 all(c['wins']>=31 for c in results['controls'].values()),
                 all(c['peak_wins']>=31 for c in results['controls'].values()),
                 all(groups[part]['fixed']>v['median'] for part in ('low_range','high_range') for v in groups[part]['controls'].values())]
    out=dict(groups=groups,checks=requirement,passes=all(requirement),median_curve=np.median(grid[:,0,:],axis=0),
             control_fixed=np.median(fixed,axis=0)[1:],control_maximum=np.median(grid,axis=0).max(axis=1)[1:])
    print('group',results,'checks',requirement,flush=True)
    if split:
        cut=len(t)//2
        for key,sl in [('early',slice(None,cut)),('late',slice(cut,None))]:
            fixed=harmonic(x[:,:,sl],t[sl],[FREQUENCY])[...,0]
            for i in range(0,len(x),32):
                grid[i:i+32]=harmonic(x[i:i+32,:,sl],t[sl],FREQS)
            out[key]=location(fixed,grid,(y>=0).ravel())
    return out


def score(folder,src):
    t=read_curves(src,20)[0][0][1][:,0]
    with np.load(folder/'bridge_dense.npz',allow_pickle=False) as data:
        true=data['seconds']
        out=dict(protocol=sha(PLAN.read_bytes()),direct_error=float(data['error']),
              frequencies=FREQS,original=evaluate(data['azimuth'],t,True),
              polar=evaluate(data['azimuth'],true,True),phase=evaluate(data['phase'],(true[:-1]+true[1:])*.5,True))
    dump(folder/'transect.json',out)
    print('result',sha((folder/'transect.json').read_bytes()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--sources',type=Path,required=True)
    p.add_argument('--step',choices=('estimate','score','both'),default='both')
    q=p.parse_args()
    if q.step!='score':read_motion(q.folder)
    if q.step!='estimate':score(q.folder,q.sources)
