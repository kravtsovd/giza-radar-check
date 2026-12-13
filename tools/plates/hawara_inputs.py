"""Audit of the sample in Carlotto 2025 (doi:10.31275/20253579), Figs 7,8,9,15.
Use PDF xrefs 34,53,58,107 (bytes below) and the native Copernicus chips
from hawara_swaths.py. Run in the directory containing the JPEGs and swaths/.
Exploratory extension of https://github.com/kravtsovd/giza-radar-check/issues/27
"""
# the display of the estimator must be tested separately from the catalogue.
from hawara_matches import np,cv,parity,bandpass,warp,refine,evaluate,getcorr,load,powers,Image,hashlib,Path,json
PICS={
 '7-34':'01231020e08cc941dbb86e88d3187e64598b22ddb5535dec891d1f31051ce9db',
 '8-53':'23218f4327f32ad6d81b22ecff725321a8d02beb7d6531aae1584139c7171f70',
 '9-58':'161d5b2e71f991fa3e8e052d925dcaf04323bf8e33ac6b61f1a2d2a8d5bd6b11',
 '14-107':'b02b342f65903e88cbed169deaf280d86173a83c97c6efde32d907d417eac32a'}
def rgb(k):
 p=Path('figure'+k+'.jpeg')
 assert hashlib.sha256(p.read_bytes()).hexdigest()==PICS[k]
 return np.asarray(Image.open(p).convert('RGB'),dtype='f')/255.
def targets():
 a,b,c,d=map(rgb,PICS)
 y,x=np.mgrid[0:606,0:193]
 q=cv.remap(a,np.float32(262.5+.9934*x+.115*y),np.float32(98-.115*x+.9934*y),cv.INTER_LINEAR)
 # Fixed projection only. JPEG channels are not raw components. The missing scores and stretches preclude an exact inversion.
 radar9=np.array([[.403733,.426986],[.450872,.676522],[.795958,-.599932]],dtype='f')
 radar8=np.array([[.366493,.397538],[-.515959,-.664943],[.407889,-.302049]],dtype='f')
 pca9=c[:,516:744,:]@radar9
 pca8=b[:,715:924,:]@radar8
 # Same procedure on purposefully unrelated channels from this paper.
 for band,n in [('vv',1),('vh',0)]:
  arr={'7':q[:,:,n],'8':b[:,238:448,n],'8pca':pca8[:,:,n],'9pca':pca9[:,:,n]}
  if band=='vv':arr.update({'15':d[3:570,214:394,1],'8optical':b[:,:211,1],'8alos':b[:,476:686,1]})
  for key,img in arr.items():
   im=np.ascontiguousarray(img)
   yield band,(key,im,parity(im,False,0),parity(im,False,1),bandpass(im))
def initial(tr,im,t):
 k,q,fit,test,h=t
 sx=71./q.shape[1];sy=222./q.shape[0]
 u,v=(311.,189.5) if tr==131 else (315.,195.)
 pad=18
 pix=warp(im,q.shape,[u,v,sx,sy],pad)
 ac=getcorr(pix,q,fit);bc=getcorr(bandpass(pix),h,fit)
 _,v1,_,(ix,iy)=cv.minMaxLoc(.5*ac+.5*bc)
 return [u+sx*(ix-pad),v+sy*(iy-pad),sx,sy]
def runone(r,p,t):
 band=r['band'];tr=r['track']
 a=np.load(p,allow_pickle=False)[::-1].astype('f')
 im=powers(a*(2.8 if band=='vh' else 1.),tr)
 par=refine(im,t,initial(tr,im,t))
 m=warp((a!=0.).astype('f'),t[1].shape,par)
 valid=m>.999
 return dict(date=r['date'][:10],track=tr,band=band,
    valid_fraction=float(valid.mean()),**evaluate(im,t,par))
def go():
 meta=[];results=[];summary=[]
 for band in ['vv','vh']:
  available=load(band=band)
  assert len(available)==121
  meta.extend({k:r[k] for k in ('id','band','date','track','sha256','source')} for r,p in available)
  for b,t in targets():
   if b!=band: continue
   z=[runone(r,p,t) for r,p in available]
   idx=np.argsort([-k['held_texture'] for k in z])
   a=z[int(idx[0])];s=z[int(idx[1])]
   first=max(z,key=lambda k:k['fit_texture'])
   date=[q for q in z if q['date']=='2023-07-06'][0]
   margin=a['held_texture']-s['held_texture']
   accepted=first==a and a['held_texture']>=.45 and margin>=.10
   summary.append(dict(panel=t[0],band=b,accepted=accepted,fit_leader=first['date'],leader=a,runner=s,margin=margin,july6=date))
   results.extend(z)
   print(t[0],b,accepted,a['date'],*[round(k['held_texture'],4) for k in (a,s,date)],a['valid_fraction'],flush=True)
 Path('hawara_inputs.json').write_text(json.dumps(dict(source=PICS,summary=summary,inputs=meta,records=results),allow_nan=False,indent=1))
if __name__=='__main__':go()

