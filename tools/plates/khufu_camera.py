"""Camera fit from border rods. No inner dimension is used.
Source in khufu_views.py. x runs to the right in the entrance view. y runs toward the back. z is up.
"""
# keep surface labels and interior colors out of the pose fit.
from khufu_views import C,D,cv,read,write,image,raster,Path,np,least_squares
from scipy.spatial.transform import Rotation
from scipy.sparse import lil_matrix
SEGS=np.array([[0,1],[1,2],[2,3],[3,0],[0,4],[1,4],[2,4],[3,4]])
LENGTH=230.4
def matrix(f,u=0.,v=0.,ratio=1.):
 return np.array([[f,0.,C[0]+u],[0.,f*ratio,C[1]+v],[0.,0.,1.]])
def initial(n,corners,f):
 k=matrix(f)
 inp=np.array(corners)
 if n==290:inp=np.array([[211.,74.],[102.,112.],[180.,219.],[305.,140.]])*5
 if n==300:inp[0]=[851.,350.]
 if n==310:inp[0]=[651.,417.]
 ok,rv,tv=cv.solvePnP(D,inp,k,None)
 assert ok
 return np.r_[rv.ravel(),tv.ravel()]
def model(z):
 return np.vstack([D,z[None,:]])
def project(K,pose,x):
 M=Rotation.from_rotvec(pose[:3]).as_matrix()
 a=np.einsum('ij,kj->ki',M,x)+pose[3:]
 b=np.einsum('ij,kj->ki',K,a)
 return b[:,:2]/b[:,2:]
def camera(K,pose):
 R=Rotation.from_rotvec(pose[:3]).as_matrix()
 t=pose[3:]
 return dict(K=K,R=R,t=t,camera=-np.einsum('ki,k->i',R,t),P=np.einsum('ij,jk->ik',K,np.c_[R,t]))
def collect(im,pred,radius):
 # Subpixel line centers from thin dark rods. Skip intersections and hidden portions.
 pp=pred[SEGS]
 uv=pp[:,1]-pp[:,0]
 uv/=np.linalg.norm(uv,axis=1)[:,None]
 perp=uv[:,[1,0]]*np.array([-1.,1.])
 t=np.linspace(.05,.95,121)
 v=np.arange(-radius,radius+.1,1.)
 points=pp[:,0,None,:]*(1.-t[None,:,None])+pp[:,1,None,:]*t[None,:,None]
 z=points[:,:,None,:]+perp[:,None,None,:]*v[None,None,:,None]
 a=cv.remap(im,z[...,0].reshape(8*len(t),-1).astype('f'),z[...,1].reshape(8*len(t),-1).astype('f'),cv.INTER_LINEAR)
 a=a.reshape(8,len(t),-1)
 # Find a plausible isolated component. Reject the image boundary.
 keep=(z[:,:,0,0]>310)&(z[:,:,-1,0]<1610)&(z[:,:,0,1]>0)&(z[:,:,-1,1]<1079)&(points[:,:,0]>325)&(points[:,:,0]<1594)
 keep&=(a[:,:,0]<.5)&(a[:,:,-1]<.5)
 mass=np.sum(a,axis=-1);pos=np.sum(a*v[None,None,:],axis=-1)/np.maximum(mass,.0001)
 sd=np.sqrt(np.sum(a*(v[None,None,:]-pos[:,:,None])**2,axis=-1)/np.maximum(mass,.0001))
 keep&=(mass>2.5)&(mass<17)&(sd<5.7)
 return points+perp[:,None,:]*pos[:,:,None],keep
def resid(q,a,k):
 pp=q[SEGS]
 uv=pp[:,1]-pp[:,0];uv/=np.linalg.norm(uv,axis=1)[:,None]
 n=uv[:,[1,0]]*np.array([-1.,1.])
 return np.einsum('epi,ei->ep',a-pp[:,0,None,:],n)[k]
def slot(n):
 return 0 if n<250 else 1 if n<380 else 2
def mask(ids):
 return np.array([slot(n) for n in ids])
def fitone(n,p,f,apex,dark):
 # Alternate reassignment with robust resection. Preserve every fifth sample as a support check.
 K=matrix(f)
 world=model(apex)
 for r in [34,30,25,20,18]:
  a,k=collect(dark,project(K,p,world),r)
  k[:,::5]=False
  g=least_squares(lambda par:resid(project(K,par,world),a,k),p,loss='soft_l1',f_scale=1.5,max_nfev=45)
  p=g.x
 return p
def inliers(n,p,K,apex,dark,rad=18,max_err=5.):
 pred=project(K,p,model(apex))
 a,k=collect(dark,pred,rad)
 ok=k.copy();ok[k]=abs(resid(pred,a,k))<=max_err
 train=ok.copy();train[:,::5]=False
 test=ok&~train
 return a,train,test,int(k.sum()),int(ok.sum())
def init():
 z=read('frame.json');group=[1490.,1390.,1250.]
 apex=np.array([0.,.5,.628])
 o={}
 for key,data in z.items():
  n=int(key);f=group[slot(n)]
  dark=raster(image(n));p=initial(n,data['corners'],f)
  pp=fitone(n,p,f,apex,dark)
  q=project(matrix(f),pp,model(apex))
  a,tr,te,orig,ok=inliers(n,pp,matrix(f),apex,dark,max_err=7.)
  err=resid(q,a,tr)
  o[key]=dict(pose=pp,fit_fraction=ok/orig,support=tr.sum(axis=1),rms=np.sqrt((err**2).mean()),yaw=camera(matrix(f),pp)['camera'])
  print(n,'%d/%d'%(ok,orig),np.round(o[key]['rms'],1),tr.sum(axis=1),np.round(q[4]/5,2))
 write('start.json',dict(apex=apex,f=group,views=o))
if __name__=='__main__' and __import__('sys').argv[1]=='init':init()
def full(ss,n,p):
 return project(matrix(*ss[3+4*slot(n):7+4*slot(n)]),p,model(ss[:3]))
def solveall(ids,ss,pp,scans,nsteps,allow=None):
 
 if allow is None:allow=list(range(3))+[7,11]
 def obj(s,n,p,u,k):
  return resid(full(s,n,p),u,k)
 for rep in range(nsteps):
  # Eliminate the independent camera poses before updating the shape parameters.
  tri=[];xx=np.eye(len(allow))*1e-8;yy=np.zeros(len(allow))
  for n in ids:
   p=pp[n]
   a,mask=scans[n][:2]
   e=obj(ss,n,p,a,mask)
   t=1e-6
   grad=np.stack([(obj(ss,n,p+t*v,a,mask)-e)/t for v in np.eye(6)],axis=1)
   steps=np.array([1.e-6]*3+[.001,.001,.001,1.e-6]*3)
   alpha=np.stack([(obj(ss+np.eye(len(ss))[j]*steps[j],n,p,a,mask)-e)/steps[j] for j in allow],axis=1)
   W=(1+(e/1.3)**2)**(-.25)
   a1=alpha*W[:,None];g1=grad*W[:,None];b1=-e*W
   l=np.linalg.lstsq(g1,np.c_[a1,b1],rcond=None)[0]
   tri.append((n,l))
   a2=a1-np.einsum("ij,jk->ik",g1,l[:,:-1]);b2=b1-np.einsum("ij,j->i",g1,l[:,-1])
   xx+=np.einsum("ji,jk->ik",a2,a2)
   yy+=np.einsum("ji,j->i",a2,b2)
  if 10 in allow:
   # Near-constant elevation makes a free pixel aspect and image center jointly ill conditioned.
   pri=np.array([0.,.5,.63]+[1360.,0.,0.,1.]*3)[allow]
   wts=1./np.array([100.,100.,100.]+[80.,20.,20.,.004]*3)[allow]**2
   xx+=np.diag(wts)
   yy+=wts*(pri-ss[allow])
  delta=np.linalg.solve(xx,yy)
  ss[allow]+=delta
  for n,l in tri:pp[n]+=l[:,-1]-np.einsum("ij,j->i",l[:,:-1],delta)
  if abs(delta).max()<1e-5:break
 return ss,pp
def sampleall(ids,ss,pp,pics,rad):
 scans={}
 for n in ids:
  w=full(ss,n,pp[n])
  a,k=collect(pics[n],w,rad)
  tr=k.copy();tr[:,::5]=False
  scans[n]=(a,tr,k&~tr)
 return scans
def group(ss,pp,scans):
 rr={}
 for n in pp:
  pred=full(ss,n,pp[n])
  a,u,v=scans[n]
  e1=resid(pred,a,u);e2=resid(pred,a,v)
  cmd=camera(matrix(*ss[3+4*slot(n):7+4*slot(n)]),pp[n])
  err=[]
  for i in range(len(SEGS)):
   mask=u.copy();mask[:i]=False;mask[i+1:]=False
   x=resid(pred,a,mask)
   err.append(None if not len(x) else [len(x),float(np.median(x)),float(np.mean(abs(x)<3))])
  rr[n]=dict(**cmd,points=pred,pose=pp[n],residuals=err,
   count=len(e1),map_error=np.median(abs(e1)),within3=np.mean(abs(e1)<3),held_count=len(e2),held_map_error=np.median(abs(e2)),held3=np.mean(abs(e2)<3))
 return dict(parameters=ss,apex_m=ss[:3]*LENGTH,all_views=rr,diagnostics=dict(
      median=np.median([r['map_error'] for r in rr.values()]),
      median_held=np.median([r['held_map_error'] for r in rr.values()]),
      median3=np.median([r['within3'] for r in rr.values()]),median_held3=np.median([r['held3'] for r in rr.values()])))
def fit():
 init=read('start.json')
 pp={int(k):np.asarray(x['pose']) for k,x in init['views'].items()}
 ids=sorted(pp)
 pics={n:raster(image(n)) for n in ids}
 ss=np.r_[init['apex'],np.array([[f,0,0,1] for f in init['f']]).ravel()]
 variants={}
 for lab,allow in [('center',[0,1,2,7,11]),('free',[0,1,2,7,8,9,11,12,13]),
                   ('aspect',[0,1,2,7,8,9,10,11,12,13,14])]:
  for r in [20,17,15]:
   scans=sampleall(ids,ss,pp,pics,r)
   ss,pp=solveall(ids,ss,pp,scans,8,allow)
  rec=group(ss,pp,scans)
  print(lab,np.round(ss,4),np.round(rec['apex_m'],2),{k:round(v,3) for k,v in rec['diagnostics'].items()},flush=True)
  write(lab+'.json',rec)
if __name__=='__main__' and __import__('sys').argv[1]=='fit':fit()

