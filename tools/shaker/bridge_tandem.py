"""Recover the paired complex histories after the two-clock response test.
https://github.com/kravtsovd/giza-radar-check/issues/20#issuecomment-7666626354
Every written case includes a brute force inverse-sum check at three time points.
"""
from bridge_tandem_response import (entry,Path,np,dump,sha,read,argparse,INDEX,PAIRS,SINGLES,STEP,WIDTH,
                                     geometry,timing,mask,RULE,FROZEN)
from bridge_cross_sites import digest
from bridge_crossing import load_raw
from scipy import fft
import time


def inputs(d):
    check=read(d/'bridge_tandem_response.json')
    assert check['protocol']==sha(RULE.read_bytes())
    assert sha((d/'bridge_swaths.json').read_bytes())==FROZEN['swath_json']
    with np.load(d/'bridge_cross_sites.npz',allow_pickle=False) as data:
        pts={k:data[k] for k in data.files}
    assert digest(pts)==FROZEN['addresses']
    return pts


def prepare(raw):
    z=raw.astype(np.complex128)
    edge=np.sin(np.arange(32)*np.pi/64)**2
    z[:32]*=edge[:,None]
    z[-32:]*=edge[::-1,None]
    return fft.fft2(z,overwrite_x=True)


def image(masked,index,local,shape,check):
    m,n=shape
    r,c=local.T
    rows,inv=np.unique(r,return_inverse=True)
    assert r.min()>=32 and r.max()<m-32
    assert 0<=c.min() and c.max()<n
    # baseband IFFT saves memory. Restore its phase with the original column numbers.
    t=fft.ifft(masked,axis=0)
    out=np.empty(len(r),np.complex128)
    for j in range(0,len(rows),28):
        use=np.where((inv>=j)&(inv<j+28))[0]
        a=fft.ifft(t[rows[j:j+28]],n=n,axis=1)
        out[use]=a[inv[use]-j,c[use]]*np.exp(2j*np.pi/n*index[0]*c[use])
    err=0.
    if check:
        ix=np.array([0,1,len(r)//2,len(r)-1])
        left=np.exp(2j*np.pi*r[ix,None]*fft.fftfreq(m))
        right=np.exp(2j*np.pi*c[ix,None]/n*index)
        exact=np.einsum('ij,jk,ik->i',left,masked,right)/(m*n)
        err=float(abs(out[ix]-exact).max()/abs(exact).max())
        assert err<1.e-8
    return out,err


def build(d,key,pts,grid):
    folder,_=entry(d,key)
    code=key[:6]
    clocks=grid[code if code in PAIRS else key]
    modes=['utc','view'] if code in PAIRS and key.endswith('08') else ['reference']
    cache=folder/'histories.npz'
    mark=folder/'histories.json'
    frozen=sha(RULE.read_bytes())
    if mark.exists():
        data=read(mark)
        assert data['protocol']==frozen and sha(cache.read_bytes())==data['sha256']
        return data
    t0=time.monotonic()
    scene,raw,y=load_raw(d,key)
    g=geometry(key,scene)
    x=prepare(raw)
    shape=pts.shape[:-1]
    p=pts.reshape(-1,2)-[y,0]
    signals={}
    receipt={}
    for name in modes:
        ticks=clocks[name]
        u=np.empty((len(p),len(ticks)),np.complex128)
        moments=[]
        errors=[]
        for j,tc in enumerate(ticks):
            idx,active=mask(g,tc)
            count=int(active.sum())
            a=x[:,idx]*active
            v,err=image(a,idx,p,x.shape,j in (0,len(ticks)//2,len(ticks)-1))
            u[:,j]=v*(x.size/count)
            moments.append([count,float(np.sum(active.sum(axis=0)*g['ka'][idx])/count)])
            errors.append(err)
            if j%30==0:print(key,name,j+1,len(ticks),round(time.monotonic()-t0,2),flush=True)
        assert np.all(np.isfinite(u))
        receipt[name]=dict(centers=ticks,checksum=max(errors),bins_and_mean_ka=moments)
        signals[name]=u.reshape(*shape,len(ticks))
    del x
    np.savez_compressed(cache,**signals)
    data=dict(protocol=frozen,raw=read(folder/'extract.json')['sha256'],source=scene['source'],
              sha256=sha(cache.read_bytes()),settings=receipt,wavenumber=scene['metadata']['Grid/Row/KCtr'])
    dump(mark,data)
    print('complete',key,round(time.monotonic()-t0,2),flush=True)
    return data


def histories(d,key):
    folder,_=entry(d,key)
    a=read(folder/'histories.json')
    cache=folder/'histories.npz'
    assert a['protocol']==sha(RULE.read_bytes()) and sha(cache.read_bytes())==a['sha256']
    with np.load(cache,allow_pickle=False) as x:
        return a,{k:x[k] for k in x.files}


def run(d):
    pts=inputs(d)
    ticks=timing(d)
    results={}
    for key in sorted(pts):
        results[key]=build(d,key,pts[key],ticks)
    dump(d/'bridge_tandem_histories.json',results)
    print('receipt',sha((d/'bridge_tandem_histories.json').read_bytes()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    q=p.parse_args()
    run(q.folder)

