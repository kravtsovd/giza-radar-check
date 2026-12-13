"""Color and shape proxies in the central region of the rotation. See issue 29.
Derived coordinates are only of the illustration. Occluded cuboids used for correspondence
do not give the interior or exterior dimensions of the royal chambers.
"""
# keep weak or bound-limited outlines visible as such.
from khufu_stairs import stackcams
from khufu_parts import *
def vivid(I):
 b,g,r=cv.split(I.astype('f'))
 orange=(r>g+36)&(g>b+26)&(r>104)
 green=(g-r>31)&(g-b>18)&(g>54)
 blue=(b>g+40)&(r>g+3)&(b>r+22)&(g<65)
 red=(r>g+55)&(g<68)&(b<r-40)&(r>100)
 dark=(np.maximum.reduce([r,g,b])<75)
 soft=((g>b+24)&(r>b+28))&(abs(r-g)<60)&(r>134)
 return (np.stack([orange,green,blue,red,dark,soft],axis=2)*255).astype(np.uint8)
def details():
 # [center, size, approximate Euler angles] from voting in the rotation only
 d={
 'red':(3,[-3.3,111.,17.,4.,4.,4.]),
 'center_top':(4,[3.,125.,55.,12.,11.,21.]),
 'center_mid':(4,[-2.,115.,26.5,7.,8.,6.]),
 'center_low':(4,[0.,117.,-26.,8.,12.,4.]),
 'rear_top':(4,[4.,169.,55.,11.,8.,9.]),
 'rear_low':(4,[-3.,164.,7.,6.,7.,6.]),
 'gallery':(4,[2.,99.,36.,5.,49.,8.,25.,0.,-1.]),
 'orange_front':(0,[1.,110.7,52.,27.,2.,2.]),
 'orange_back':(0,[1.,139.,52.,26.,2.,2.]),
 }
 for i,ss in enumerate(('l','r')):
  t=2*i-1.
  d['orange_'+ss]=(0,[1.+13.*t,125.,52.,2.,28.,2.])
  d['orange_'+ss+'_low']=(0,[[ -13.,14.5][i],79.,52.,2.,16.,2.])
  d['orange_'+ss+'_high']=(0,[[-14.,15.7][i],99.,52.,2.,10.,2.])
  d['green_'+ss+'_low']=(1,[[-13.,14.5][i],91.,52.,4.,6.,4.])
  d['green_'+ss+'_high']=(1,[[-14.,15.7][i],108.,52.,4.,6.,4.])
  d['green_'+ss+'_rear']=(1,[[-32.,35.][i],150.,52.,4.,6.,4.])
  d['strut_'+ss+'_rear']=(4,[[-32.,35.][i],156.,52.,1.,19.,1.])
  d['strut_'+ss+'_diag']=(4,[[ -34.,36.][i],134.,52.,1.,49.,1.,0.,0.,t*78.])
  for j,y in enumerate([111.,125.,135.,139.]):
   d['strut_'+ss+str(j)]=(4,[[-36.,39.][i],y,52.,50.,1.,1.])
 return d
def aligned(ns,k):
 ds=[]
 for n in ns:
  m=vivid(image(n))[:,:,k].copy()
  a=cv.morphologyEx(m,cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
  d=cv.distanceTransform(255-a,cv.DIST_L2,3)-cv.distanceTransform(a,cv.DIST_L2,3)
  ds.append(np.round(4.*np.clip(d,-30.,30.)).astype('b'))
 return np.stack(ds)
def innerfit(name,seed,C,P,ns,maps):
 origin=np.zeros(9);origin[:len(seed)]=seed
 large='center' in name or name=='gallery'
 d=np.array(([6.,8.,8.] if large else [4.,4.,4.])+np.minimum(origin[3:6]*.6,10.).tolist()+([7.,4.,5.] if name=='gallery' else [0.,0.,0.]))
 if 'strut' in name:d[6:]=[10.,7.,12.]
 lo,hi=origin-d,origin+d
 which=d>0
 def expand(p):
  v=origin.copy();v[which]=p
  return v
 train=[j for j,n in enumerate(ns) if n>=250 and n not in CHECK]
 p=origin[which]
 for w in [6.,3.,1.4]:
  h=support(expand(p),C,ns)
  g=tuple(v[np.isin(h[0],train)] for v in h)
  step=least_squares(lambda v:np.r_[dist(expand(v),g,P,maps),(v-origin[which])*3/d[which]],p,bounds=(lo[which],hi[which]),loss='cauchy',f_scale=w,max_nfev=28)
  p=step.x
 u=expand(p);lim=np.flatnonzero(which&((u-lo<.04)|(hi-u<.04)))
 return dict(par=u,at_bound=lim,vertices=verts(u))
def grade(p,ns,C,P,maps):
 h=support(p,C,ns)
 j,i,k,t=h
 a=np.einsum("ijc,ec->iej",P[:,:,:3],verts(p))+P[:,None,:,3]
 a=a[:,:,:2]/a[:,:,2:]
 uv=a[j,i]*(1.-t[:,None])+a[j,k]*t[:,None]
 x,y=uv.T
 use=(x>=0)&(x<1918)&(y>=0)&(y<1078)
 d=abs(dist(p,h,P,maps))
 z=[]
 for a,n in enumerate(ns):
  sub=j==a
  ok=sub&use
  if ok.any():
   v=d[ok]; z.append([n,int(sub.sum()),len(v),round(float(np.median(v)),3),round(float(np.mean(v<4)),3)])
 return z
def quality(stats,ns,C):
 use={n for n,total,seen,med,frac in stats if seen>=.7*total and frac>=.5}
 val=sorted(use & {n for n in ns if n in CHECK or n<250})
 h=np.array([np.rad2deg(np.arctan2(q[0],LENGTH*.5-q[1])) for q,n in zip(C,ns) if n in use])
 span=0 if len(h)<2 else float(np.max(abs((h[:,None]-h[None,:]+180)%360-180)))
 return dict(usable=len(use),held=len(val),side=sum(n<250 for n in val),span=round(span,1),projected_ok=bool(len(use)>=3 and span>30))
def go(src):
 ns,C,P=stackcams(src)
 short=read(src+'_parts.json');out={}
 allparts=details()
 for k in [0,1,3,4,'grey','neutral','green']:
  maps=aligned(ns,k) if isinstance(k,int) else dists(ns,k)
  if isinstance(k,int):
   tmp={name:innerfit(name,q,C,P,ns,maps) for name,(t,q) in allparts.items() if k==t}
  else:
   tmp={name:dict(par=np.array(v['par']),at_bound=v['at_bound'],vertices=v['vertices']) for name,v in short.items()
       if k==('green' if name=='green' else 'neutral' if name in ('left','right') else 'grey')}
  for name,entry in tmp.items():
   p=entry['par']
   stats=grade(p,ns,C,P,maps)
   gradecard=quality(stats,ns,C)
   print(name,*np.round(p[:6],2),'support',gradecard['usable'],gradecard['held'],gradecard['side'],'lim',list(map(int,entry['at_bound'])),flush=True)
   out[name]=dict(**entry,quality=gradecard,edge_px=stats)
  del maps
 write(src+'_verify.json',out)
if __name__=='__main__':go(sys.argv[1])

