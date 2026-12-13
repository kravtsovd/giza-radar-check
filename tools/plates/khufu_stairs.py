"""Approximate the visible outline of the pair of stairs. Local axes in khufu_camera.py.
The source appears to use multiple overlapping solids, including a separate cap at the foot.
Use per-view silhouette support, not the union as a measurement of solid volume.
"""
# count and measure visible treads before reading the dimensioned figure.
from khufu_parts import *
def stackcams(src):
 ns,cams,P=grab(src)
 m,c,q=grab("side")
 v=np.linalg.norm(c[:,:2]-np.array([[0.,LENGTH*.5]]),axis=1)/LENGTH
 angles=np.rad2deg(np.arctan2(c[:,0],LENGTH*.5-c[:,1]))
 check=(abs((angles+(np.array(m)-222.)*2.95+180)%360-180)<4.)&(abs(v-np.median(v))<.05)
 return ns+[n for i,n in enumerate(m) if check[i]],np.vstack([cams,c[check]]),np.vstack([P,q[check]])
def seed(s):
 # x at the first leading edge and the back, width, z at underside ends, 7 y, then 6 top levels
 if s<0:return np.array([-89.,-58.,11.,-5.,50.,3.,23.,49.,77.,102.,128.,166.,10.,24.,33.,42.,50.,60.])
 return np.array([98.,56.,11.,-6.,50.,3.,29.,57.,82.,108.,134.,166.,9.,20.,30.,40.,50.,60.])
def model(p):
 x0,x1,w,z0,z1=p[:5]
 y=p[5:12];top=p[12:]
 slope=(x1-x0)/(y[-1]-y[0])
 a=(y-y[0])/(y[-1]-y[0])
 x=x0+(x1-x0)*a
 bottom=z0+(z1-z0)*a
 # Top and bottom at the two ends of each step. The step is a slanted prism in plan.
 z=np.arange(6)[:,None]+(V[None,:,1]>0).astype(int)
 dx=V[:,0][None,:]*w/2./np.sqrt(1.+slope*slope)
 return np.stack([x[z]+dx,y[z]-slope*dx,np.where(V[None,:,2]<0,bottom[z],top[:,None])],axis=-1)
def proj(P,xyz):
 b=np.einsum("jcd,ed->jec",P[:,:,:3],xyz.reshape(-1,3))+P[:,None,:,3]
 return b[:,:,:2]/b[:,:,2:]
def hull_support(p,P,idx):
 v=proj(P,model(p))
 keep=[]
 for i in idx:
  q=v[i].reshape(-1,8,2)
  o=np.floor(q.min(axis=(0,1))-5).astype('i')
  box=np.zeros(tuple(np.ceil(q.max(axis=(0,1))-o+5).astype('i')[::-1]),np.uint8)
  for a,step in enumerate(q):
   js=cv.convexHull(step.astype('f'),returnPoints=False).ravel()
   cv.fillConvexPoly(box,np.rint(step[js]-o).astype('i'),255)
  for a,step in enumerate(q):
   js=cv.convexHull(step.astype('f'),returnPoints=False).ravel()
   for j,k in zip(js,np.roll(js,-1)):
    x,y=step[j],step[k]
    if np.linalg.norm(y-x)<2:continue
    d=(y-x)[[1,0]]*[1.,-1.];d*=2.1/np.linalg.norm(d)
    t=(np.arange(13)+.5)/13.
    uv=(1.-t[:,None])*x+t[:,None]*y-o
    face=np.rint(uv+d).astype('i')
    back=np.rint(uv-d).astype('i')
    ok=box[face[:,1],face[:,0]]!=box[back[:,1],back[:,0]]
    if ok.sum()>1:
     keep.extend((i,8*a+j,8*a+k,f) for f in t[ok])
 return tuple(x.astype(int) if j!=3 else x for j,x in enumerate(np.array(keep).T))
def terr(p,h,P,maps):
 j,i,k,t=h
 a=proj(P,model(p))
 uv=a[j,i]*(1.-t[:,None])+a[j,k]*t[:,None]
 x,y=uv.T
 assert min(x.min(),y.min())>=0 and x.max()<1919. and y.max()<1079.
 u=x.astype(int);v=y.astype(int)
 dx=x-u;dy=y-v
 return ((1.-dx)*((1.-dy)*maps[j,v,u]+dy*maps[j,v+1,u])+dx*((1.-dy)*maps[j,v,u+1]+dy*maps[j,v+1,u+1]))*.25
def stairs(src):
 ns,C,P=stackcams(src)
 out={}
 for s in (-1,1):
  subset=[j for j,n in enumerate(ns) if n<380 and C[j,0]*s>80.]
  m=[ns[i] for i in subset]
  Q=P[subset]
  train=[j for j,n in enumerate(m) if n not in CHECK and (n>=250 or n%8!=2)]
  # Side sequence is 134,138... every other frame is used for the check.
  maps=dists(m,'pale')
  start=seed(s);p=start.copy()
  size=np.array([8.,8.,4.,8.,8.]+7*[11.]+6*[6.])
  for w in [9.,6.,4.,2.5,2.,1.5]:
   h=hull_support(p,Q,train)
   a=least_squares(lambda v:np.r_[terr(v,h,Q,maps),(v-start)*5/size],p,bounds=(start-size,start+size),loss="cauchy",f_scale=w,max_nfev=32)
   p=a.x
  h=hull_support(p,Q,range(len(m)))
  err=abs(terr(p,h,Q,maps))
  rec=[]
  for j,n in enumerate(m):
   q=err[h[0]==j];rec.append([n,'fit' if j in train else 'check',len(q),np.median(q),np.mean(q<4)])
  out['left' if s<0 else 'right']=dict(p=p,shape=model(p),error=rec,at_bound=np.flatnonzero(abs(abs(p-start)-size)<.01))
  print(src,s,np.round(p,2),np.round(np.median([r[3:] for r in rec if r[1]=='check'],axis=0),3),flush=True)
 write(src+'_stairs.json',out)
if __name__=='__main__':stairs(sys.argv[1])

