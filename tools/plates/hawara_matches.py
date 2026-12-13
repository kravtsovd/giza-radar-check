"""Image attribution for Carlotto Figure 14 using independent blocks.
Source page 13 in https://doi.org/10.31275/20253579 (PDF xref 86).
All coordinates refer to the supplied grayscale JPEG at its native resolution.
"""
# the date in the caption does not assign a sample to an orbit.
import json,sys,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image
FILE='2b809bbf2fb67e380466eb57d9b869c965c57580fd47a1c6852935e3d6270f0c'
base=Path('.')
def load(d='swaths',band='vv'):
 found=[]
 for p in sorted((base/d).glob('*_'+band+'.json')):
  r=json.loads(p.read_text())
  f=p.with_suffix('.npy')
  assert r['sha256']==hashlib.sha256(f.read_bytes()).hexdigest()
  if band=='vv' and d=='swaths':assert r['radius']==360 and r['flight']=='ascending'
  found.append((r,f))
 return found
def frame(no):
 im=base/'fig86.jpeg'
 assert hashlib.sha256(im.read_bytes()).hexdigest()==FILE
 pix=np.asarray(Image.open(im),dtype=np.float32)
 assert pix.shape==(708,1004)
 x0=[0,255,509,763][no%4 if no>3 else no-1]
 y0,h=(0,353) if no<4 else (373,335)
 return pix[y0:y0+h,x0:x0+240]
def parity(img,top,n):
 y,x=np.mgrid[:img.shape[0],:img.shape[1]]
 keep=((x//32+y//32)%2==n)&(x%32>=5)&(x%32<27)&(y%32>=5)&(y%32<27)
 keep&=(x>=6)&(y>=6)&(y<img.shape[0]-6)&(x<img.shape[1]-6)
 if top:
  # Three right-hand swath boundaries do not carry speckle. Give all dates the same column mask.
  keep&=(x<137)
 return keep
def median(track):
 v=[pp for r,pp in load() if r['track']==track]
 a=np.median(np.stack([np.load(p,allow_pickle=False)[::-1, :] for p in v[::4]]),axis=0)
 return a.astype('f')
def powers(img,track):
 lo,hi=(62,300) if track==58 else (43,247)
 return np.clip((img.astype('f')-lo)/(hi-lo),0.,1.)
def resample(a,x,y):
 import cv2
 return cv2.remap(a,np.asarray(x,dtype='f'),np.asarray(y,dtype='f'),cv2.INTER_LINEAR)
def coarse():
 import cv2 as cv
 cv.setNumThreads(1)
 for tr in (58,131):
  img=powers(median(tr),tr)
  for k in range(1,8):
   a=frame(k)
   mask=parity(a,k<4,0).astype('f')
   # Masked covariance with a constant term, search near the pyramid.
   n=mask.sum()
   ref=a/255.
   t=(ref-(ref*mask).sum()/n)*mask
   records=[]
   for scale in np.arange(.46,1.31,.02):
    cx,cy=(110,194) if k<4 else (101,175)
    that=40
    step_x=np.arange(a.shape[1]+2*that,dtype='f')-that-cx
    step_y=np.arange(a.shape[0]+2*that,dtype='f')-that-cy
    x,y=np.meshgrid(360+scale*step_x,360+scale*step_y)
    b=resample(img,x,y)
    s=cv.matchTemplate(b,mask,cv.TM_CCORR)
    e=cv.matchTemplate(b*b,mask,cv.TM_CCORR)
    g=cv.matchTemplate(b,t,cv.TM_CCORR)/np.sqrt(np.maximum(e-s*s/n,1.e-5)*(t*t).sum())
    _,v,_,(ix,iy)=cv.minMaxLoc(g)
    records.append((v,scale,360+(ix-that)*scale-cx*scale,360+(iy-that)*scale-cy*scale))
   print(tr,k,np.round(max(records),4),flush=True)
if __name__=='__main__' and sys.argv[1]=='coarse':coarse()
# macrostructure can align two dates; the fine texture should favor the same acquisition.
import cv2 as cv
cv.setNumThreads(1)
def bandpass(x):
 return x-cv.GaussianBlur(x,(11,11),2.,borderType=cv.BORDER_REFLECT)
def corr(a,b):
 a=a.astype(float)-a.mean();b=b.astype(float)-b.mean()
 return float((a*b).mean()/max(np.sqrt((a*a).mean()*(b*b).mean()),1.e-9))
def target(k):
 q=frame(k)/255.
 fit=parity(q,k<4,0)
 test=parity(q,k<4,1)
 return k,q,fit,test,bandpass(q)
def warp(im,shape,par,offset=0):
 x0,y0,sx,sy=par
 m=np.array([[sx,0,x0-sx*offset],[0,sy,y0-sy*offset]],dtype=float)
 return cv.warpAffine(im,m,(shape[1]+offset*2,shape[0]+offset*2),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
def getcorr(b,ref,keep):
 mask=keep.astype('f')
 n=mask.sum();t=(ref-ref[keep].mean())*mask
 s=cv.matchTemplate(b,mask,cv.TM_CCORR)
 e=cv.matchTemplate(b*b,mask,cv.TM_CCORR)
 return cv.matchTemplate(b,t,cv.TM_CCORR)/np.sqrt(np.maximum(e-s*s/n,1.e-5)*(t*t).sum())
def init(im,t):
 k,q,fit,test,h=t
 top=k<4
 scale=.58 if top else .78
 x,y=(294.5,259.) if top else (278.5,232.)
 pad=17
 params=(x,y,scale,scale)
 pix=warp(im,q.shape,params,pad)
 ac=getcorr(pix,q,fit)
 bc=getcorr(bandpass(pix),h,fit)
 opt=.65*ac+.35*bc
 _,v,_,(ix,iy)=cv.minMaxLoc(opt)
 return [x+scale*(ix-pad),y+scale*(iy-pad),scale,scale]
def refine(im,t,p):
 k,q,fit,test,h=t
 y,x=np.where(fit)
 y=y[::3].astype('f');x=x[::3].astype('f')
 xa=x.mean();ya=y.mean()
 xx=(x-xa)/100.;yy=(y-ya)/100.
 target=q[y.astype(int),x.astype(int)]
 target=(target-target.mean())/target.std()
 # Bilinear analytic gradients. Translation plus two independent scales, no arbitrary displacement field.
 s=np.array([p[0]+p[2]*xa,p[1]+p[3]*ya,p[2]*100.,p[3]*100.],dtype=float)
 lo=s-[4.,4.,2.,2.];hi=s+[4.,4.,2.,2.]
 srcs=[cv.GaussianBlur(im,(7,7),.85),im]
 for cnt in range(12):
  b=srcs[0 if cnt<4 else 1]
  ix=s[0]+s[2]*xx;iy=s[1]+s[3]*yy
  u=ix.astype(np.int32);v=iy.astype(np.int32)
  dx=ix-u;dy=iy-v
  z00=b[v,u];zx=b[v,u+1]-z00;zy=b[v+1,u]-z00;zxy=b[v+1,u+1]-z00-zx-zy
  zs=z00+dx*zx+dy*zy+dx*dy*zxy
  e=zs-zs.mean()
  gx=zx+dy*zxy;gy=zy+dx*zxy
  J=np.stack([gx,gy,gx*xx,gy*yy,e,np.ones_like(e)],axis=1)
  coef=np.sum(target*e)/max(np.sum(target.astype(float)**2),1.e-8)
  r=target*coef-e
  d=np.linalg.solve(np.einsum("ki,kj->ij",J,J)+np.eye(J.shape[1])*1.e-5,np.einsum("ki,k->i",J,r))
  s=np.clip(s+np.clip(d[:4],-.7,.7),lo,hi)
  if cnt>=6 and np.max(abs(d[:4]))<.0005:break
 return [s[0]-.01*s[2]*xa,s[1]-.01*s[3]*ya,.01*s[2],.01*s[3]]
def evaluate(im,t,p):
 k,q,fit,test,h=t
 pix=warp(im,q.shape,p)
 w=bandpass(pix)
 return dict(panel=k,origin_scale=[round(float(i),7) for i in p],
  fit_n=int(fit.sum()),test_n=int(test.sum()),fit_texture=corr(w[fit],h[fit]),held_texture=corr(w[test],h[test]),
  fit_level=corr(pix[fit],q[fit]),held_level=corr(pix[test],q[test]))
def one(r,fp,targets):
 tr=r['track']
 im=powers(np.load(fp,allow_pickle=False)[::-1],tr)
 return dict(id=r['id'],date=r['date'],track=tr,flight=r['flight'],input_sha256=r['sha256'],
             frames=[evaluate(im,t,refine(im,t,init(im,t))) for t in targets])
def summarise(all_fits):
 summary=[]
 for k in range(1,8):
  z=sorted([dict(id=r['id'],date=r['date'],track=r['track'],flight=r['flight'],**r['frames'][k-1]) for r in all_fits],key=lambda r:-r['fit_texture'])
  ts=sorted(z,key=lambda r:-r['held_texture'])
  lead=ts[0]['held_texture']-ts[1]['held_texture']
  ok=ts[0]['id']==z[0]['id'] and ts[0]['held_texture']>=.45 and lead>=.10
  summary.append(dict(matched=ok,panel=k,margin=lead,fit_first=z[0]['id'],test_top=ts[:2]))
  print(k,ok,ts[0]['date'][:10],ts[0]['track'],*[round(ts[0][j],4) for j in ['fit_texture','held_texture','fit_level','held_level']],round(lead,3),flush=True)
 return summary
def main():
 cur=load()
 targets=[target(k) for k in range(1,8)]
 dest=base/'matches_aws'
 dest.mkdir(exist_ok=True)
 sig=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 for r,p in cur:
  of=dest/(p.stem+'.json')
  if of.exists() and json.loads(of.read_text()).get('method')==sig:continue
  b=one(r,p,targets)
  of.write_text(json.dumps(dict(method=sig,**b),allow_nan=False))
 all_fits=[json.loads((dest/(p.stem+'.json')).read_text()) for r,p in cur]
 z=summarise(all_fits)
 (base/'hawara_matches.json').write_text(json.dumps(dict(n=len(cur),source_figure_sha256=FILE,summary=z,records=all_fits),allow_nan=False,indent=1))
if __name__=='__main__' and sys.argv[1]=='fit':main()


