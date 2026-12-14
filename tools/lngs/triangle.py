"""An ellipse-to-ellipse transfer, tested on the unmarked slide.
https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7692557934
Input: 1920x1080 RGB frame of https://www.youtube.com/watch?v=JUdocRQ7NyQ&t=2770s
The target and illustration boxes were read from the next slide at 2782 s.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
T=np.array([[1477.,582],[1541.,569],[1571.,608]])
SRC=np.array([[1459,524],[1606,639]])
DST=np.array([[777,385],[1019,571]])
ART=[1204,327,1616,747]
BLUE=[292,318,1167,754]
CTRL=[-30,-15,0,15,30]
SCALE=[.6,.8,1.,1.2,1.4]
FILE='6ed6215be223c99e08657fb895be69fedbee59cff53c28984aaa30a5dcd1b053'
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7692557934'

def grid(roi):
    a,b,c,d=roi
    x,y=np.meshgrid(np.arange(-(c-a)//12-1,(c-a)//12+2),np.arange(-(d-b)//12-1,(d-b)//12+2))
    return np.stack((x.ravel(),y.ravel()),1)*12

def stencil(p,step,width):
    # rail distance stays fixed across scale searches in the same image.
    u=np.roll(p,-1,axis=0)-p
    m=np.column_stack([-u[:,1],u[:,0]])/np.linalg.norm(u,axis=1,keepdims=True)
    t=.2+.6*(np.arange(64)+.5)/64
    v=np.array([0.,step,-step])[:,None]+np.array([-width,0.,width])
    a=p[:,None,:]+t[None,:,None]*u[:,None,:]
    return a[:,:,None,None,:]+m[:,None,None,None,:]*v[None,:,:,None]

def inside(q,roi,centres):
    lo,hi=np.reshape(roi,(2,2))
    m=q.reshape(-1,2)
    return np.all((m.min(0)+centres>=lo)&(m.max(0)+centres<=hi),axis=-1)

def direct(a,q):
    xy=q.reshape(-1,2)
    z=map_coordinates(a,xy[:,::-1].T,order=1,mode='constant',cval=np.nan).reshape(q.shape[:-1])
    return (z[:,:,:,0,:]-z[:,:,:,1:,:].mean(3)).mean((2,3))

def sparse(a,q,delta):
    # on integer translations the bilinear weights are exactly reusable.
    u=q.reshape(3,-1,2)
    w=np.tile(np.repeat([1.,-.5,-.5],3),64)/192.
    lo=np.floor(u).astype(int)
    f=u-lo
    weight=[];ij=[]
    for shift in ((0,0),(0,1),(1,0),(1,1)):
        ij.append(lo+shift)
        weight.append(w[None,:]*np.prod(np.where(shift,f,1.-f),axis=-1))
    indices=np.concatenate(ij,axis=1)
    value=np.concatenate(weight,axis=1)
    out=[]
    for i,j in zip(indices,value):
        addr=(i[:,1]*a.shape[1]+i[:,0])
        m,inv=np.unique(addr,return_inverse=True)
        z=np.bincount(inv,weights=j)
        addr2=delta[:,1]*a.shape[1]+delta[:,0]
        result=np.einsum('ij,j->i',a.ravel()[m[None,:]+addr2[:,None]],z)
        out.append(result)
    return np.stack(out,axis=1)

def report(b,delta):
    origin=(delta==0).all(1)
    far=(delta**2).sum(1)>=48**2
    assert origin.sum()==1 and far.sum()
    z=b[origin][0]
    rows=[]
    for near,r in zip(np.r_[z,z.min()],np.column_stack([b[far],b[far].min(1)]).T):
        at=int((r>=near-1.e-10).sum())
        rows.append(dict(contrast=near,at_least=at,total=len(r),fraction=at/len(r),control_max=r.max(),median=np.median(r)))
    return dict(sides=rows[:3],minimum=rows[3],passes=bool(rows[-1]['fraction']<=.05 and z.min()>0))
def fixed(img,p,where,step,factor):
    c=grid(where)
    q=stencil(p,step*factor,3*factor)
    d=c[inside(q,where,c)]
    b=sparse(img,q,d)
    error=0.
    for j in range(0,len(d),64):
        ix=slice(j,j+64)
        ref=direct(img,q[None,...]+d[ix,None,None,None,None,:])
        error=max(error,np.max(abs(ref-b[ix])))
    assert error<1.e-9
    return dict(rail_pixels=step*factor,max_check_error=error,**report(b,d))

def flexible(img,p):
    c=grid(BLUE)
    near=c[np.linalg.norm(c,axis=1)<=36]
    centre=DST.mean(0)
    shapes=[];params=[]
    for k in SCALE:
        for deg in CTRL:
            s=np.sin(np.deg2rad(deg));g=np.cos(np.deg2rad(deg))
            p1=centre+k*(p-centre)@np.array([[g,s],[-s,g]])
            shapes.append(stencil(p1,14,3))
            params.append((k,deg))
    # A location qualifies only if every shape at every offset stays on the raster.
    pts=np.stack(shapes).reshape(-1,2)
    corners=np.stack((pts.min(0)+near.min(0),pts.max(0)+near.max(0)))
    base=c[inside(corners,BLUE,c)]
    pool,inv=np.unique((base[:,None,:]+near).reshape(-1,2),axis=0,return_inverse=True)
    all_scores=np.stack([sparse(img,q,pool)[inv.ravel()].reshape(len(base),len(near),3) for q in shapes],axis=1)
    flat=all_scores.reshape(len(base),-1,3)
    win=flat.min(2).argmax(axis=1)
    out=flat[np.arange(len(base)),win]
    i=win[(base==0).all(1)][0]
    k,deg=params[i//len(near)]
    return dict(best_scale=k,angle_clockwise=deg,offset=near[i%len(near)].tolist(),
        trials_per_location=len(near)*len(shapes),**report(out,base))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frame',type=Path)
    parser.add_argument('output',type=Path)
    a=parser.parse_args()
    digest=hashlib.sha256(a.frame.read_bytes()).hexdigest()
    im=np.asarray(Image.open(a.frame).convert('RGB')).astype('d')
    assert im.shape==(1080,1920,3)
    v=DST[0]+(T-SRC[0])*(DST[1]-DST[0])/(SRC[1]-SRC[0])
    vm=v.copy();vm[:,1]=2*DST[:,1].mean()-v[:,1]
    answer=dict(plan=PLAN,clean_input_sha256=digest,exact_pinned_image=digest==FILE,
        source_xy=T.tolist(),target_xy=v.tolist(),fixed={})
    for channel,points,box,factor,key in [(0,T,ART,.6,'control_red'),(2,v,BLUE,1,'blue'),(0,v,BLUE,1,'red'),
                            (2,vm,BLUE,1,'mirror_blue'),(0,vm,BLUE,1,'mirror_red')]:
        series=[fixed(im[:,:,channel].copy(),points,box,h,factor)for h in (14,9,21)]
        answer['fixed'][key]=series
        for r in series:
            print(key,round(r['rail_pixels'],1),[round(float(w['contrast']),2)for w in r['sides']],r['minimum']['at_least'],r['minimum']['total'],r['passes'])
    answer['pass_both']=all(answer['fixed'][k][0]['passes']for k in ('control_red','blue'))
    answer['flexible']=flexible(im[:,:,2].copy(),v)
    print('matched control and target',answer['pass_both'])
    f=answer['flexible']
    print('best',f['offset'],f['best_scale'],f['angle_clockwise'],f['minimum'])
    a.output.write_text(json.dumps(answer,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main()
