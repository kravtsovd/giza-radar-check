"""Metric check from the black frame of the authors' Khufu rotation clip.
https://www.harmonicsar.com/The_Great_Pyramid.html, issue #29. Inputs must be obtained from the authors.
"""
# the published internal dimensions play no role in estimating pose.
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy.optimize import least_squares
import cv2 as cv
cv.setNumThreads(1)
F=Path(__file__).resolve().parent
C=np.array([959.5,539.5])
D=np.array([[-.5,0,0],[.5,0,0],[.5,1,0],[-.5,1,0]])
MOV='891a306f11da3b7656231b44debb636b676663b03c45f6b41a63346a2ae3b48b'
def encode(q):
 if isinstance(q,np.ndarray):return q.tolist()
 if isinstance(q,np.generic):return q.item()
 raise TypeError(type(q))
def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):Path(p).write_text(json.dumps(x,default=encode,allow_nan=False,indent=1)+'\n')
def image(i):
 a=cv.imread('asset/%04d.jpg'%(i//2))
 assert a.shape==(1080,1920,3)
 return a
def raster(im):
 b,g,r=np.moveaxis(im.astype('f'),2,0)
 return np.minimum(1.,np.maximum(0.,(94.-(b*.6+g*.3+r*.1))/44.))
def rod(p,q,dark,rad=15):
 u=q-p;n=np.linalg.norm(u);u=u/n;m=np.array([-u[1],u[0]])
 t=np.linspace(.045,.955,int(max(80,n/2)))
 v=np.arange(-rad,rad+.1,.5)
 z=p+t[:,None]*n*u
 pts=z[:,None,:]+m*v[None,:,None]
 a=cv.remap(dark,pts[:,:,0].astype('f'),pts[:,:,1].astype('f'),cv.INTER_LINEAR)
 b=cv.GaussianBlur(a,(13,1),1.5)
 # A missing section, a corner or a join should not drive the line fit.
 support=np.sum(a,axis=1)*.5
 pos=np.sum(a*v,axis=1)/np.maximum(.0001,np.sum(a,axis=1))
 w=(support>2.0)&(support<16.)&(a[:,0]<.55)&(a[:,-1]<.55)
 if w.sum()<12:return np.array([*m,m@p]),[0,0,1e3,0]
 A=np.c_[1.-t,t]
 r=least_squares(lambda h:(np.einsum("ij,j->i",A[w],h)-pos[w]),[0.,0.],loss='soft_l1',f_scale=1.)
 err=abs(np.einsum("ij,j->i",A,r.x)-pos)
 ok=(err<1.75)&w
 if ok.sum()>8:
  off=np.linalg.lstsq(A[ok],pos[ok],rcond=None)[0]
 else:off=r.x
 p=p+off[0]*m;q=q+off[1]*m
 m=np.array([p[1]-q[1],q[0]-p[0]])
 m/=np.linalg.norm(m)
 return np.r_[m,p@m],[ok.mean(),np.ptp(t[ok]) if ok.any() else 0.,float(np.median(err[w])),float(np.median(support[w]))]
def lines(im,initial):
 a=initial[:4];d=raster(im)
 for rad in [25,20,15,13,13]:
  z=[rod(p,q,d,rad) for p,q in zip(a,np.roll(a,-1,axis=0))]
  b=np.stack([u[0] for u in z])
  qa=np.stack([u[1] for u in z])
  ids=[[-1,0],[0,1],[1,2],[2,3]]
  candidate=np.stack([np.linalg.solve(b[k,:2],b[k,2]) for k in ids])
  if abs(candidate-a).max()>110:break
  a=candidate
 return dict(corners=a,lines=b,support=qa)
def run():
 z={}
 for i,values in read('base_seeds.json').items():
  a=np.asarray(values,dtype=float)*5.+2.
  n=int(i)
  item=lines(image(n),a)
  q=item['support'];diff=np.max(abs(a[:4]-item['corners']),axis=1)
  z[i]=item
  if np.min(q[:,0])<.24 or diff.max()>24:print(i,np.round(diff,1),'fractions',np.round(q[:,0],2),'span',np.round(q[:,1],2))
 write('frame.json',z)
if __name__=='__main__':run()

