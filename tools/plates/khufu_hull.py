"""Triangulation of colored features from a rotating illustration. See khufu_camera.py."""
# a vote counts visible color along a ray, not matter at that position.
from khufu_camera import *
def mats(source):
 return {int(k):np.array(x['P']) for k,x in read(source+'.json')['all_views'].items()}
def colors(I):
 b,g,r=cv.split(I.astype('f'))
 G=(g-r>31)&(g-b>18)&(g>54)
 L=cv.cvtColor(I,cv.COLOR_BGR2GRAY)
 flat=(np.maximum.reduce([r,g,b])-np.minimum.reduce([r,g,b])<44)&(r>b-25)
 pale=flat&(L>=165)
 grey=flat&(L>=56)&(L<165)
 return (np.stack([G,pale,grey],axis=2)*255).astype(np.uint8)
def sample(I,P,xyz):
 a=np.einsum('cd,...d->...c',P[:,:3].astype('f'),xyz)+np.float32(LENGTH*P[:,3])
 u=(a[...,0]/a[...,2]);v=(a[...,1]/a[...,2])
 return cv.remap(I,u.astype('f'),v.astype('f'),cv.INTER_LINEAR)
def learn(source,use=None):
 return {n:(P,colors(image(n))) for n,P in mats(source).items() if use is None or n in use}
def votes(bank,xyz):
 return np.mean([sample(I,P,xyz) for P,I in bank.values()],axis=0)/255.
def slices():
 bank=learn('free')
 x,y=np.meshgrid(np.arange(-160,161,1),np.arange(-30,256,1))
 xy=np.stack([x,y],axis=-1).astype('f')
 for z in range(-30,131,5):
  a=votes(bank,np.dstack([xy,np.ones_like(x)*z]).astype('f'))
  b=a[:,:,0];c=a[:,:,1];d=a[:,:,2]
  f='ks/z%03d.png'%z
  cv.imwrite(f,np.uint8(a[:,:,[1,0,2]]*255))
  zz=[]
  for r in [b,c,d]:
   p=np.unravel_index(r.argmax(),r.shape)
   zz.extend([round(float(r[p]),2),int(x[p]),int(y[p]),int((r>.66).sum())])
  print(z,*zz,flush=True)
if __name__=='__main__':slices()

