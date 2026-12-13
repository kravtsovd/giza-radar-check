from khufu_camera import *
def circle(phi,r,z,u,b,f):
 a=np.deg2rad(phi)
 x=np.array([np.cos(a),np.sin(a),0.])
 pos=np.r_[r*np.sin(a),.5-r*np.cos(a),z]
 w=np.r_[0.,.5,0.]-pos
 w/=np.linalg.norm(w)
 y=np.cross(w,x)
 R=np.stack([x,y,w])
 dp=np.linalg.solve(matrix(f),[u,b,1.])
 T=Rotation.align_vectors([dp/np.linalg.norm(dp)],[[0.,0.,1.]])[0].as_matrix()
 R=T@R
 return np.r_[Rotation.from_matrix(R).as_rotvec(),-R@pos]
def baseline(n):
 a=-(n-222.)*2.95
 k=np.deg2rad(a)
 u=203+5.8*np.sin(k)+2*np.cos(k)
 b=116.0+.35*np.cos(k)-.5*np.sin(k)
 return [a,1.758,.065,u*5+2,b*5+2,1360.]
def startview(n):
 vec=baseline(n)
 return circle(*vec)
def close_rods(n,apex,dark):
 t=np.linspace(.05,.95,81)
 t=t[(np.arange(len(t))%5)>0]
 grid=np.ones((4,4),np.uint8)
 dd=cv.distanceTransform(255-cv.erode(np.uint8(dark>.67)*255,grid),cv.DIST_L2,3)
 dd=np.minimum(dd,135.)
 f=1360.
 world=model(apex)
 def fun(x):
  q=project(matrix(f),circle(*x,f),world)[SEGS]
  p=q[:,0:1]*(1.-t[None,:,None])+q[:,1:2]*t[None,:,None]
  a=np.clip(p.reshape(-1,2),0.,[1918,1078])
  i,j=a.astype(int).T
  dx,dy=(a-a.astype(int)).T
  w=(1.-dy)*((1.-dx)*dd[j,i]+dx*dd[j,i+1])+dy*((1.-dx)*dd[j+1,i]+dx*dd[j+1,i+1])
  return np.r_[w[:len(w)//2]*.75,w[len(w)//2:],(x-x0)/np.array([1.,.012,.004,5.,2.])]
 x0=np.array(baseline(n)[:5])
 p=x0
 for h in [9.,3.5]:
  p=least_squares(fun,p,loss='soft_l1',f_scale=h,max_nfev=55).x
 return circle(*p,f)
def run(ids,source='free',prefix='side'):
 ss=np.array(read(source+'.json')['parameters'])
 apex=ss[:3];ss[3]=1360.
 pics={n:raster(image(n)) for n in ids}
 pp={}
 for n in ids:
  p=close_rods(n,apex,pics[n])
  pp[n]=fitone(n,p,ss[3],apex,pics[n])
 for r in [21,18,16,14]:
  scans=sampleall(ids,ss,pp,pics,r)
  ss,pp=solveall(ids,ss,pp,scans,7,[3,4,5])
 rec=group(ss,pp,scans)
 print(source,'side',np.round(ss[3:7],3),rec['diagnostics'])
 for n,row in rec['all_views'].items():
  d=row['camera']-np.array([0.,.5,0.])
  delta=(np.rad2deg(np.arctan2(d[0],-d[1]))-baseline(n)[0]+180.)%360.-180.
  print(n,round(delta,2),np.round([np.linalg.norm(d[:2]),d[2]],3),np.round([row['map_error'],row['within3']],2),''.join('.' if e and e[0]>=9 and e[2]>.5 else 'x' for e in row['residuals']),flush=True)
 write(prefix+'.json',rec)
if __name__=='__main__':run(list(range(134,247,4)))

