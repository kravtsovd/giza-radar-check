"""Separate spatial interference from temporal aliasing on the same bridge.
https://github.com/kravtsovd/giza-radar-check/issues/18#issuecomment-7666266677
The stationary response is determined by the aperture mask and signed separation only.
"""
from bridge_polar import (np,Path,argparse,read,dump,sha,source,fft,inputs,HERE,CENTERS,spectrum,frequency_axes,
                          window,inverse,samples,START)
PAIR=HERE/'bridge_pair_plan.json'
TIMES=np.linspace(CENTERS[0],CENTERS[-1],2*len(CENTERS)-1)
BANDS=('all','low','middle','high')
NGAPS=44


def image_at(b,index,pts,n):
    m=b.shape[0]
    r,c=pts.T
    r=r-START
    t=fft.ifft(b,axis=0)
    out=np.empty(len(r),np.complex128)
    for off in range(0,m,32):
        ix=np.where((r>=off)&(r<off+32))[0]
        if not len(ix):continue
        a=fft.ifft(t[off:off+32],n=n,axis=1)
        out[ix]=a[r[ix]-off,c[ix]]*np.exp(2j*np.pi*index[0]/n*c[ix])
    return out


def compute(d):
    # support masks sum exactly. Reconstruct the all-band response by the count-weighted sum.
    rec,s,marks,previous=samples(d)
    assert read(PAIR)['location']==read(d/'spatial_id.json')['addresses']
    assert np.max(abs(np.diff(s[:,:,:33,1],axis=1)))<=NGAPS
    points=s.reshape(-1,2)
    old=previous['complex_center'][0].reshape(len(points),-1)
    z,info=source(d)
    a=spectrum(z)
    kr,ky,valid=frequency_axes(info,z.shape)
    ix=np.where(valid)[0]
    groups=np.array_split(ix[np.argsort(kr[ix])],3)
    labels=np.full(len(kr),-1,int)
    for i,g in enumerate(groups):labels[g]=i
    shape=(4,len(TIMES))
    u=np.empty((4,len(points),len(TIMES)),np.complex128)
    h=np.zeros(shape+(2*NGAPS+1,),np.complex128)
    kr_mean=np.zeros(shape)
    ka_mean=np.zeros(shape)
    counts=np.zeros(shape,int)
    bins=np.arange(-NGAPS,NGAPS+1)
    direct=[]
    for j,tc in enumerate(TIMES):
        index,ok,w=window(info,kr,ky,valid,tc)
        support=a[:,index]*ok
        basis=np.exp(-2j*np.pi*index[:,None]/z.shape[1]*bins[None,:])
        for k in range(4):
            mask=ok if k==0 else ok&((labels==k-1)[:,None])
            hist=mask.sum(axis=0)
            count=hist.sum()
            counts[k,j]=count
            h[k,j,:]=np.einsum('k,ki->i',hist,basis)/count
            ka_mean[k,j]=np.sum(hist*ky[index])/count
            kr_mean[k,j]=np.sum(mask.sum(axis=1)*kr)/count
            if k>0:
                b=support*mask
                u[k,:,j]=image_at(b,index,points,z.shape[1])*a.size/count
                if j in (0,33,68):
                    subset=np.asarray([0,len(points)//2,len(points)-1])
                    vals,err=inverse(b,index,points[subset],z.shape,True)
                    assert np.allclose(vals[:,3]*a.size/count,u[k,subset,j],rtol=1.e-8,atol=1.e-9)
                    direct+=err
        assert np.sum(counts[1:,j])==counts[0,j]
        u[0,:,j]=np.einsum('i,ip->p',counts[1:,j],u[1:,:,j])/counts[0,j]
        if j%10==0:print(j+1,len(TIMES),counts[:,j],flush=True)
    err=float(abs(u[0,:,::2]-old).max()/abs(old).max())
    assert err<1.e-9
    assert np.allclose(h[:,:,NGAPS],1.) and np.allclose(h, np.conj(h[:,:,::-1]))
    ky_slope=np.polyfit(TIMES,ka_mean.T,1)[0]
    pred=abs(ky_slope)*21*info['Grid/Col/SS']
    dest=d/'bridge_pair.npz'
    np.savez_compressed(dest,u=u.reshape(4,*s.shape[:-1],len(TIMES)),h=h)
    dump(d/'bridge_split.json',dict(basis=sha(PAIR.read_bytes()),samples=sha(dest.read_bytes()),
         prior=rec['samples'],bands=BANDS,grid=TIMES,counts=counts,gaps=bins,ky=ka_mean,kr=kr_mean,
         predicted_21=pred,step=info['Grid/Col/SS'],radial=info['Grid/Row/KCtr'],max_direct=max(direct),
         doubled_error=err,scope='Same samples at double frame rate. No extra independent acquisitions.'))
    print('max direct',max(direct),'same images',err,'beat Hz',pred,flush=True)


def pairs(d):
    v=read(d/'bridge_split.json')
    assert v['basis']==sha(PAIR.read_bytes())
    dest=d/'bridge_pair.npz'
    assert v['samples']==sha(dest.read_bytes())
    with np.load(dest,allow_pickle=False) as a:
        s=inputs(d)
        return v,s,a['u'],a['h']


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    q=p.parse_args()
    compute(q.folder)

