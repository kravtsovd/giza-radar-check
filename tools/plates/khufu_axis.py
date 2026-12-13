"""Interval support along the fitted white bars. Same scale as khufu_camera.py.
Source and units in issue 29. A matching projection is not a solid voxel.
"""
# extrapolated endpoints and visible stations need different labels.
from khufu_check import *
def make(P,xyz):
 p=np.einsum('ij,dej->dei',P,np.concatenate([xyz,np.ones((*xyz.shape[:-1],1))],axis=-1))
 return (p[:,:,:2]/p[:,:,2:]).astype('f')
def parts(ns,P,src):
 a=read(src+'_parts.json')
 tpl={}
 for key in ('left','right','cross','high','shaft','green'):
  p=np.array(a[key]['par'])
  axis=int(key in ('left','right'))
  k=3+axis
  t=np.arange(-p[k]/2.-22.5,p[k]/2.+22.5,.25)
  m=np.zeros((len(t),9,3))
  m[:,:,axis]=t[:,None]
  l=np.array([[x,z] for x in [-.27,0.,.27] for z in [-.27,0.,.27]])
  m[:,:,1-axis]=l[:,0]*p[4-axis]
  m[:,:,2]=l[:,1]*p[5]
  R=Rotation.from_euler('xyz',p[6:],degrees=True).as_matrix()
  xyz=np.einsum("rij,dj->rid",m,R)+p[:3]
  tpl[key]=dict(t=t,l=p[k],q=xyz,minp=p[:3]-p[k]*R[:,axis]/2.,maxp=p[:3]+p[k]*R[:,axis]/2.,axis=R[:,axis],support=[])
 for n,Q in zip(ns,P):
  im=colors(image(n))
  for key,f in tpl.items():
   uv=make(Q,f['q'])
   a=cv.remap(im,uv,None,cv.INTER_LINEAR)
   ok=(uv[:,:,0]>0)&(uv[:,:,0]<1919)&(uv[:,:,1]>0)&(uv[:,:,1]<1079)
   b=(a[:,:,0] if key=='green' else np.maximum(a[:,:,1],a[:,:,2]) if key in ('left','right') else a[:,:,2])
   f['support'].append(np.where(ok,b/255.,np.nan))
 for key,f in tpl.items():
  a=np.nanmean(f['support'],axis=(0,2))
  t=f['t'];L=f['l'];ranges=[]
  for threshold in [.4,.5,.6,.7,.8]:
   good=np.flatnonzero(a>=threshold)
   seg=np.split(good,np.flatnonzero(np.diff(good)>1)+1)
   c=max(seg,key=len)
   if len(c):
    ranges.append([threshold,t[c[0]],t[c[-1]],(t[c[-1]]-t[c[0]]),f['q'][c[0],4],f['q'][c[-1],4]])
  f.pop('support');f.pop('q')
  f.update(agreement=a,ranges=ranges)
  print(key,np.round(f['minp'],2),np.round(f['maxp'],2),round(L,1),np.round([[r[1],r[2],r[3]] for r in ranges],1).tolist(),flush=True)
 return tpl
if __name__=='__main__':
 src=sys.argv[1]
 ns,C,P=stackcams(src)
 write(src+'_intervals.json',parts(ns,P,src))

