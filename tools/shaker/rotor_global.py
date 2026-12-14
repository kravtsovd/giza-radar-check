"""Regrid a central angular band without a local shift, for the phase sign test in issue 30.
Positive path means positive compensation phase on the stored data.
"""
# a full image versus a predicted point helps separate a phase sign reversal from bad local registration.
from rotor_sign_field import get,Path,r,np,fft,ArgumentParser,json
from scipy.ndimage import uniform_filter,map_coordinates
from scipy import signal
from scipy.stats import spearmanr
import time
NR=4096
NA=4096
AZ=2.
RG=r.C/(2*r.DF*NR)
def coeff(index):
    lo=np.floor(index).astype(int)
    f=index-lo
    return lo,[(-f*(f-1)*(f-2)/6).astype('f'),((f+1)*(f-1)*(f-2)/2).astype('f'), (-(f+1)*f*(f-2)/2).astype('f'),((f+1)*f*(f-1)/6).astype('f')]
def regrid(st):
    # The current scene is sufficiently oversampled across the 5 km footprint for this magnitude diagnostic.
    rr=r.FREF+r.DF*np.arange(-NR//2,NR//2)
    ky=2*rr/r.C
    ka=np.fft.fftshift(np.fft.fftfreq(NA,AZ))
    ray=st['a']/st['b']
    assert np.all(np.diff(ray)<0)
    use=np.flatnonzero(abs(ray)<1.02*ka.max()/ky.min())
    assert np.all(np.diff(use)==1)
    steer=ray[use]
    f=np.empty((len(use),NR),dtype='c8')
    phase=np.empty_like(f)
    raw=np.memmap(st['path'],dtype='>i2',mode='r',offset=st['off'],shape=(r.ROWS,r.COLS,2))
    for k in range(0,len(use),128):
        u=use[k:k+128]
        z=raw[u]
        rf=rr[None,:]/st['b'][u,None]
        idx=(rf-r.F0)/r.DF
        m,w=coeff(idx)
        assert m.min()>0 and m.max()+2<r.COLS
        a=np.zeros_like(idx,dtype='c8')
        for j,y in enumerate(w):
            part=z[np.arange(len(u))[:,None],m+j-1]
            a+=y*(part[:,:,0].astype('f')+1j*part[:,:,1].astype('f'))
        f[k:k+len(u)]=a*st['w'][u,None]
        phase[k:k+len(u)]=np.exp((2j*np.pi/r.C)*st['delta'][u,None]*rf)
    print('raster',f.shape,RG,AZ,flush=True)
    for sign in [1,-1]:
        x=f*(phase if sign==1 else phase.conj())
        v=np.empty((NA,NR),dtype='c8')
        for i in range(0,NA,96):
            g=ka[i:i+96,None]/ky
            # Desired ray is ka/ky, array values are decreasing.
            indices=np.interp(-g,-steer,np.arange(len(steer)),left=np.nan,right=np.nan)
            assert np.isfinite(indices).all()
            m,w=coeff(indices)
            dest=sum(x[m+j-1,np.arange(NR)]*q for j,q in enumerate(w))
            v[i:i+len(g)]=dest
        v*=np.sqrt(np.outer(np.hanning(NA),np.hanning(NR))).astype('f')
        out=(fft.ifft2 if sign==1 else fft.fft2)(v,norm='ortho',overwrite_x=True,workers=1)
        yield sign,abs(fft.fftshift(out))
def reference(sc,batch):
    key=batch/'image_blocks.npy'
    if key.is_file():return np.load(key,allow_pickle=False)
    shape=(sc.im['rows']//64*64,sc.im['columns']//8*8)
    blocks=[]
    for start in range(0,shape[0],1024):
        n=min(1024,shape[0]-start)
        y=sc.read((start,0),(n,shape[1]))
        blocks.append(abs(y).reshape(n//64,64,-1,8).mean(axis=(1,3)))
    q=np.concatenate(blocks)
    np.save(key,q)
    return q
def reference_grid(sc,batch):
    g=sc.g
    r0,a0=g['scene_reference_point_row_col']
    data=reference(sc,batch)
    ai=(np.arange(len(data))*64+31.5-a0)*g['col_sample_spacing']
    ri=(np.arange(data.shape[1])*8+3.5-r0)*g['row_sample_spacing']
    keep_a=np.flatnonzero(abs(ai)<=2300)
    keep_r=np.flatnonzero(abs(ri)<=1600)
    return data[np.ix_(keep_a,keep_r)],np.meshgrid(ai[keep_a],ri[keep_r],indexing='ij')
def std(y):
    v=np.log(np.maximum(y.astype('d'),1.e-10))
    return (v-v.mean())/v.std()
def compare(a,b):
    u,v=std(a),std(b)
    cross=signal.fftconvolve(u,v[::-1,::-1],mode='full')/u.size
    d=np.unravel_index(np.argmax(cross),cross.shape)
    k,l=np.array(d)-np.array(a.shape)+1
    g=np.s_[max(0,k):a.shape[0]+min(0,k):5,max(0,l):a.shape[1]+min(0,l):5]
    j=np.s_[max(0,-k):a.shape[0]-max(0,k):5,max(0,-l):a.shape[1]-max(0,l):5]
    rank=spearmanr(a[g].ravel(),b[j].ravel()).statistic
    return dict(log_at_zero=float((u*v).mean()),log_best=float(cross[d]),shift_bins=[int(k),int(l)],rank_at_best_every_fifth=float(rank))
def run(folder,batch,proof):
    st,src=get(folder)
    truth,grid=reference_grid(st['sc'],batch)
    st['sc'].f.close()
    out=dict(source=src,shape=list(truth.shape),checks=[])
    g=st['sc'].g
    out['step_m']=[g['col_sample_spacing']*64,g['row_sample_spacing']*8]
    np.save(batch/'image_compare.npy',truth)
    for sign,m in regrid(st):
        v=uniform_filter(m,size=(3,3))
        q=map_coordinates(v,[grid[0]/AZ+NA//2,grid[1]/RG+NR//2],order=1)
        np.save(batch/f'comparison_{sign}.npy',q)
        checks=compare(q,truth)
        out['checks'].append(dict(path=sign,**checks))
        print(sign,checks,flush=True)
    r.save(proof/'rotor_global.json',out)
if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    for name in ['folder','batch','proof']:cli.add_argument(name,type=Path)
    args=cli.parse_args()
    run(args.folder,args.batch,args.proof)

