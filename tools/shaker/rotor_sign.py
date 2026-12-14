"""Audit which complex path sign makes the Hartelbrug image. Uses the same comparison as tools/clock/native.py.
The eight hub tests assume the physical sign used by the two Giza passes. Check it explicitly here.
https://github.com/kravtsovd/giza-radar-check/issues/30
"""
# a plausible angular sign does not establish that a point is at the intended place.
import json,time,struct,zlib,sys
from pathlib import Path
import numpy as np
from scipy import fft,signal
from types import SimpleNamespace
from argparse import ArgumentParser
from rotor_epoch import obtain,Reader,digest,SLC
import rotor as r
from native import raw_view,look,SHAPE,A,R,cut,coh
CHIP=(3328,1024)
FILE=SLC.replace('_extended.json','.tif')
HASH='4fe47e594176fdee91e9e82e3b7d9babd549cdb241783b0d1926456ee866fd73'
def image(folder):
    path=folder/'hartel_t4_chip.npy'
    if not path.is_file():
        f=Reader(FILE,None)
        head=f.block(0,8192)
        assert digest(head)=='daf8bdc796eb68c63a1c8ebb334d4711deef4621a9ed64e0dc5abe46b691bcae'
        start=struct.unpack_from('<Q',head,8)[0]
        tail=f.block(start,135992)
        assert digest(tail)=='82e880d9ca1d42ea5de5c326edb01479b51dd3a1ef1947472bac79c158d44201'
        tags={key:(typ,n,v) for key,typ,n,v in (struct.unpack_from('<HHQQ',tail,8+i*20) for i in range(struct.unpack_from('<Q',tail,0)[0]))}
        def tag(k,fmt):
            _,n,v=tags[k]
            return np.frombuffer(tail,dtype=fmt,count=n,offset=v-start)
        at=tag(324,'<u8')
        counts=tag(325,'<u4')
        assert tags[256][2]==11337 and tags[322][2]==tags[323][2]==512
        tiles=[]
        for n in range(6,39):
            i=n*23+2
            raw=f.block(int(at[i]),int(counts[i]))
            d=np.frombuffer(zlib.decompress(raw),dtype='<i2').reshape(512,512,2)
            tiles.append(d[:,:,0].astype('f')+1j*d[:,:,1].astype('f'))
        x=np.vstack(tiles)[256:]
        assert x.dtype==np.complex64 and x.shape==(16640,512)
        np.save(path,x)
    assert r.sha(path)==HASH
    return np.load(path,allow_pickle=False)
def scene(folder):
    p,t,dt,d=r.meta(folder/r.URL.split('/')[-1])
    s,m,receipts=obtain(folder)
    g=s['image']['image_geometry']
    sc=SimpleNamespace(collect=s,im=s['image'],g=g)
    ref,row,col,up,normal=[np.array(g[k],float) for k in ('scene_reference_point_ecef','row_direction','col_direction','ground_plane_normal','slant_plane_normal')]
    u=np.zeros((len(p),3))
    for j in (1,8):
        z=ref-p[:,j:j+3]
        u+=.5*z/np.linalg.norm(z,axis=1,keepdims=True)
    delta=r.paths(p,ref[None,:])[:,0]
    z=u-u.dot(normal)[:,None]*up/np.dot(up,normal)
    a=z.dot(col)
    b=z.dot(row)
    theta=np.arctan2(a,b)
    ideal=np.polynomial.polynomial.polyval(p[:,34],g['polar_angle_polynomial']['coefficients'])
    diff=float(np.max(abs(theta-ideal)))
    assert diff<3.e-6
    s0=SimpleNamespace(sc=sc,day='20230308',path=folder/r.URL.split('/')[-1],width=r.COLS,
                  off=r.FIRST,carrier=r.FREF,step=r.DF,layout={'count':r.ROWS},ix=np.arange(r.ROWS),
                  theta=theta,delta=delta,a=a,b=b,t=p[:,34],w=p[:,17])
    return vars(s0),dict(**receipts,source=r.URL,slc=FILE,chip_hash=HASH,angle_discrepancy_rad=diff,
            center_path_m=[float(delta.min()),float(delta.max())])
def peaks(z,x):
    y=z[::8].astype('D')
    energy=signal.fftconvolve(abs(y)**2,np.ones(x.shape),mode='valid')
    field=signal.fftconvolve(y,np.conj(x[::-1,::-1]),mode='valid')
    score=abs(field)/(np.sqrt(np.maximum(1.e-24,energy))*np.linalg.norm(x))
    mid=np.array(score.shape)//2
    assert abs(score[tuple(mid)]-coh(cut(z),x))<1.e-6
    # Show both the global maximum and the near-origin one. Retain the same 8:1 sample pitch as at Giza.
    shift=np.mgrid[:score.shape[0],:score.shape[1]].transpose(1,2,0)-mid
    shift*=np.array([8,1])
    near=np.max(abs(shift)/[128.,40.],axis=2)<=1.
    pos=np.unravel_index(score.argmax(),score.shape)
    pn=np.unravel_index(np.where(near,score,0.).argmax(),score.shape)
    return dict(origin=float(score[tuple(mid)]),best=float(score[pos]),offset=shift[pos].tolist(),
        near=float(score[pn]),near_offset=shift[pn].tolist())
def run(folder,proof):
    st,src=scene(folder)
    sc=st['sc']
    g=sc.g
    x=image(folder)
    centers=np.array([[6500,1160],[10900,1360],[14900,1170],[17400,1390]])
    mid=g['scene_reference_point_row_col'][::-1]
    grid=dict(sites=list(range(len(centers))),rc=centers,
              r=(centers[:,1,None]-mid[1]+R)*g['row_sample_spacing'],
              a=(centers[:,0,None]-mid[0]+A)*g['col_sample_spacing'])
    rows=[]
    for angle in [0.,-.06,.06]:
        ph,note=raw_view(st,grid,angle)
        pairs=[]
        for i,center in enumerate(centers):
            j,k=center-CHIP-np.array(SHAPE)//2
            patch=x[j:j+SHAPE[0],k:k+SHAPE[1]]
            assert patch.shape==SHAPE
            spec=fft.fft2(patch,workers=1)
            for sign in [1,-1]:
                img=look(sc,center,angle,sign,image=spec)
                for path,w in zip([1,-1],ph[:,i]):
                    data=peaks(img,w if sign==path else w.conj())
                    pairs.append(dict(i=i,slc=sign,path=path,**data))
        rows.append(dict(angle=angle,raw=note,comparisons=pairs))
        print(angle,[(s,l,[round(q['near'],3) for q in pairs if q['path']==s and q['slc']==l]) for s in (1,-1) for l in (1,-1)],flush=True)
    r.save(proof/'rotor_sign.json',dict(inputs=src,centers=centers.tolist(),readings=rows))
if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('output',type=Path)
    o=cli.parse_args()
    run(o.folder,o.output)

