"""Size consistency in a published 3D diagram, not an estimate of rock geometry.
See https://github.com/kravtsovd/giza-radar-check/issues/29
Run after khufu_camera.py. The columns are in metres per 230.4 m black base side.
"""
# independent views test an image model, without using printed numbers as constraints.
from khufu_hull import read,write,Path,np,cv,colors,image,LENGTH,least_squares
from scipy.spatial.transform import Rotation
import itertools,sys
V=np.array(list(itertools.product([-1.,1.],repeat=3)))
E=np.array([(i,j) for i in range(8) for j in range(i) if np.sum(V[i]!=V[j])==1])
F=np.flatnonzero([True])
CHECK=(250,270,300,330,360,390,410,428,456,488)
def initial():
 seeds={'green': [1.,62.,51.,55.,29.,9.,0.,0.,0.],
        'cross':[4.,61.4,-13.,279.,7.,9.,0.,0.,0.],
        'shaft': [4.,14.,-15.,174.,11.,11.,0.,0.,0.],
        'high':[4.,169.,54.,122.,8.,9.,0.,0.,0.],
        'left':[-75.,111.,-40.,10.,226.,10.,-30.,0.,-.9],
        'right':[88.,108.,-38.,10.,218.,10.,-30.,0.,-2.],
     }
 for side,xs in [('north',[-66.,-42.,-18.,23.,49.,73.]),('south',[-54.,-27.,3.,37.,64.])]:
  for j,x in enumerate(xs):
   fore=side=='north'
   seeds[side+str(j+1)]=[x,-3. if fore else 32.,-15.,10.,24.,10.,0.,0.,0.]
 return seeds
def verts(p):
 return np.einsum('ed,cd->ec',V*p[3:6]*.5,Rotation.from_euler('xyz',p[6:],degrees=True).as_matrix())+p[:3]
def grab(src):
 q=read(src+'.json')['all_views']
 ns=[int(k) for k in q]
 cams=np.stack([z['camera'] for z in q.values()])*LENGTH
 P=np.stack([z['P'] for z in q.values()])
 P[:,:,3]*=LENGTH
 return ns,cams,P
def dists(ns,kind):
 out=[]
 for n in ns:
  im=colors(image(n))
  a=im[:,:,0] if kind=='green' else im[:,:,2] if kind=='grey' else np.maximum(im[:,:,1],im[:,:,2])
  # Vertical joins between model parts can be occluded. Do not force a match across the full outline.
  mask=cv.morphologyEx(a,cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
  q=cv.distanceTransform(255-mask,cv.DIST_L2,3)-cv.distanceTransform(mask,cv.DIST_L2,3)
  out.append(np.round(4.*np.clip(q,-31.,31.)).astype(np.int8))
 return np.stack(out,axis=0)
def support(p,cams,ns,omit=False):
 r=Rotation.from_euler('xyz',p[6:],degrees=True).as_matrix()
 d=np.einsum("ij,jk->ik",cams-p[:3],r)
 vis=np.where(d>p[3:6]/2.,1,np.where(d<(-p[3:6]/2.),-1,0))
 ok=np.sum((vis[:,None,:]==V[E][None,:,0,:])&(V[E][None,:,0,:]==V[E][None,:,1,:]),axis=2)==1
 j,ei=np.where(ok)
 t=(np.arange(17)+.5)/17.
 i,k=E[ei].T
 return np.repeat(j,len(t)),np.repeat(i,len(t)),np.repeat(k,len(t)),np.tile(t,len(j))
def dist(p,h,P,maps):
 j,i,k,t=h
 points=np.einsum('ncd,ed->nec',P[:,:,:3],verts(p))+P[:,None,:,3]
 a=points[:,:,:2]/points[:,:,2:]
 uv=a[j,i]*(1.-t[:,None])+a[j,k]*t[:,None]
 x,y=uv[:,0],uv[:,1]
 m=(x>=0)&(x<1918)&(y>=0)&(y<1078)
 x=np.clip(x,0.,1917.);y=np.clip(y,0.,1077.)
 u=x.astype(int);v=y.astype(int)
 dx=x-u;dy=y-v
 return np.where(m,((1.-dx)*((1.-dy)*maps[j,v,u]+dy*maps[j,v+1,u])+dx*((1.-dy)*maps[j,v,u+1]+dy*maps[j,v+1,u+1]))*.25,0.)
def bounds(name,p):
 if name in ('left','right'):q=[8.,10.,10.,5.,25.,5.,6.,6.,5.]
 elif name=='green':q=[10.,16.,11.,17.,25.,7.,4.,5.,7.]
 elif name in ('shaft','high','cross'):q=[8.,6.,6.,18.,5.,6.,4.,2.,2.]
 else:q=[4.,6.,5.,5.,10.,6.,2.,2.,3.]
 return p-q,p+q
def fit(ns,cams,P,maps,name,p0,subset,prior=None):
 bound=bounds(name,p0)
 p=p0.copy() if prior is None else prior.copy()
 for z in [7.,3.,1.5]:
  h=support(p,cams,ns)
  use=np.isin(h[0],subset)
  g=tuple(a[use] for a in h)
  opt=least_squares(lambda y:dist(y,g,P,maps),p,bounds=bound,loss="cauchy",f_scale=z,max_nfev=36,ftol=1e-6)
  p=opt.x
 h=support(p,cams,ns);d=abs(dist(p,h,P,maps))
 stats=[]
 for i,n in enumerate(ns):
  q=d[h[0]==i]
  stats.append([n,round(float(np.median(q)),3),round(float(np.mean(q<4)),3)])
 lim=((p-bound[0]<.01)|(bound[1]-p<.01))
 return dict(par=p,edge_px=stats,at_bound=np.flatnonzero(lim),vertices=verts(p))
def run(src):
 ns,cams,P=grab(src);out={}
 train=[i for i,n in enumerate(ns) if n not in CHECK]
 seeds=initial()
 for ty,names in [('green',['green']),('neutral',['left','right']),('grey',[k for k in seeds if k not in ('left','right','green')])]:
  maps=dists(ns,ty)
  for name in names:
   a=fit(ns,cams,P,maps,name,np.array(seeds[name]),train)
   print(src,name,np.round(a['par'],2),'bounds',a['at_bound'],np.round(np.median([w[1:] for w in a['edge_px'] if w[0] in CHECK],axis=0),2),flush=True)
   out[name]=a
  del maps
 write(src+'_parts.json',out)
if __name__=='__main__':run(sys.argv[1])

