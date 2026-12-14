"""Compare shared display transforms on four figures in two conference edits.
https://github.com/kravtsovd/giza-radar-check/issues/10#issuecomment-7689125193
Use the exact same frames and input file as sphinx_editions.py.
"""
import argparse,json,hashlib,itertools
from pathlib import Path
import numpy as np
import cv2
import sphinx_editions as se

PLAN='https://github.com/kravtsovd/giza-radar-check/issues/10#issuecomment-7689125193'
X,Y=np.arange(6,90),np.arange(4,40)
SCALES=tuple(range(84,117,4))
def axis(center,coords,edge,shifts):
    # compare the predeclared bounds on integer hundredths so a one-pixel boundary cannot change with rounding.
    for scale,offset in itertools.product(SCALES,shifts):
        co=100*(center+offset)+scale*(coords-center)
        assert (co==np.round(co)).all()
        mask=(co>=100)&(co<=100*edge)
        p=co[mask].astype(int)
        yield scale,offset,coords[mask],p//100,(p%100)/100.

def angles(a):
    gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY).astype(float)
    return np.stack([cv2.Sobel(gray,cv2.CV_64F,i,1-i,ksize=3)for i in (0,1)],axis=2)

def apply(c,d,U,V):
    _,_,x,i,a=c
    _,_,y,j,b=d
    s=V[:,:,i,:]*(1-a[None,:,None])+V[:,:,i+1,:]*a[None,:,None]
    val=s[:,j,:,:]*(1-b[:,None,None])+s[:,j+1,:,:]*b[:,None,None]
    return U[:,y,:,:][:,:,x,:],val

def corr(U,V):
    def unit(x):
        y=x-x.mean(axis=(1,2),keepdims=True)
        z=y.reshape(len(y),-1)
        return z/np.linalg.norm(z,axis=1,keepdims=True)
    u,v=map(unit,(U,V))
    return np.einsum('ij,kj->ik',u,v)

def key(c,d):
    return (c[0],d[0],c[1],d[1])

def coords(k):
    a,b,x,y=map(int,k)
    return dict(sx=a/100.,sy=b/100.,dx=x,dy=y)

def sweep(U,V):
    # For the search we need only correlations on the diagonal (matching views).
    # Sum over the width first. Reuse each result for every vertical scale and offset.
    # Covariance uses the common mask after each transform, channel by channel.
    results={}
    height=list(axis(21.5,Y,42,range(-6,7)))
    def dot(A,B):
        return np.einsum('ijkc,ilkc->ijl',A,B)
    for c in axis(47.5,X,94,range(-9,10)):
        _,_,x,i,a=c
        R=U[:,:,x,:]
        E=V[:,:,i,:]*(1-a[None,:,None])+V[:,:,i+1,:]*a[None,:,None]
        R1=R.sum(axis=2)
        E1=E.sum(axis=2)
        R2=np.einsum('ijkc,ijkc->ij',R,R)
        E2=np.einsum('ijkc,ijkc->ij',E,E)
        E3=np.einsum('ijkc,ijkc->ij',E[:,:-1],E[:,1:])
        cross=dot(R,E)
        for d in height:
            _,_,y,j,b=d
            n=len(x)*len(y)
            if 5*n<4*len(X)*len(Y):continue
            m=1-b
            u=R1[:,y].sum(1)
            v=(E1[:,j]*m[:,None]+E1[:,j+1]*b[:,None]).sum(1)
            r=R2[:,y].sum(1)-np.sum(u*u,axis=1)/n
            e=(E2[:,j]*m*m+2*m*b*E3[:,j]+E2[:,j+1]*b*b).sum(1)-np.sum(v*v,axis=1)/n
            z=(cross[:,y,j]*m+cross[:,y,j+1]*b).sum(1)-np.sum(u*v,axis=1)/n
            score=z/np.sqrt(r*e)
            assert np.isfinite(score).all()
            results[key(c,d)]=(score,c,d)
    return results

def evaluate(a):
    src=json.loads(se.S.read_bytes())
    ia,u=se.read(a.italian,src['it'])
    ea,v=se.read(a.english,src['en'])
    assert ia['original_bytes'] and ea['original_bytes']
    U,V=np.asarray(u,dtype=float),np.asarray(v,dtype=float)
    Ug,Vg=[np.array(list(map(angles,r)))for r in (u,v)]
    data=sweep(U,V)
    keys=sorted(data)
    scores=np.stack([data[k][0] for k in keys])
    overall=np.argmax(scores.mean(axis=1))
    fitted=np.argmax(scores,axis=0)
    def detail(k):
        score,c,d=data[k]
        A,B=apply(c,d,U,V)
        color=corr(A,B)
        grad=corr(*apply(c,d,Ug,Vg))
        np.testing.assert_allclose(np.diag(color),score,atol=1e-10,rtol=0)
        return dict(mapping=coords(k),coverage=A.shape[1]*A.shape[2]/(len(X)*len(Y)),color=color.tolist(),gradient=grad.tolist())
    ref=se.compare(u,v)
    identity=detail((100,100,0,0))
    for f in ('color','gradient'):np.testing.assert_allclose(ref[f],identity[f],atol=1e-11,rtol=0)
    for k in keys[::173]:detail(k)
    held=[]
    for i,view in enumerate(src['labels']):
        candidates=np.delete(scores,i,axis=1).mean(1)
        ix=int(np.argmax(candidates))
        p=detail(keys[ix])
        row=p['color'][i];m=row[i]-np.delete(row,i).max()
        g=p['gradient'][i][i]
        j=int(fitted[i])
        single=detail(keys[j])
        held.append(dict(view=view,training_mean=float(candidates[ix]),transfer=p,own_color=row[i],
           edge=g,margin=float(m),passed=bool(row[i]>.9 and g>.65 and m>0),
           individual_color_limit=single['color'][i][i],individual_best=single))
    return dict(plan=PLAN,input_it=ia,input_en=ea,design=hashlib.sha256(se.S.read_bytes()).hexdigest(),
         transforms=len(keys),rejected=len(SCALES)**2*19*13-len(keys),held=held,passed=sum(p['passed'] for p in held),
         all_views_exploratory=detail(keys[overall]),baseline=identity)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('italian','english','out'):parser.add_argument('--'+k,type=Path,required=True)
    args=parser.parse_args()
    result=evaluate(args)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('eligible',result['transforms'],'passed',result['passed'])
    for item in result['held']:
        print(item['view'],item['transfer']['mapping'],*[round(item[k],6)for k in ('own_color','edge','margin','individual_color_limit')])

