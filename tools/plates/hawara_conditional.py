"""Conditional means and squared prediction errors, a diagnostic of Carlotto 2025, pp.416,422.
Inputs: 2023 Copernicus Sentinel-2 L2A and Sentinel-1 RTC, same pixel centers (Planetary Computer).
Design: hawara_followup.txt, first experiment hawara_design.txt. Run from the directory of the opt/ and rtc/ chips.
"""
# a conditional mean makes signed residuals balance, not squared residuals.
from hawara_transfer import digest,H,shifts,gridkey,templates,metric,Path,json,np
def chip(p):
 meta=json.loads(p.read_text())
 a=p.with_suffix('.npy')
 assert digest(a)==meta['sha256']
 key=gridkey(meta)
 assert key==(32636,295870.,3240190.,280.)
 x=np.load(a,allow_pickle=False).astype(np.float64)
 assert x.shape==(560,560)
 # 400 native cells centered on the edge of the cell containing the test point, offset -1.19 m east, +5.12 m north.
 return meta,x[80:480,80:480]
def optical(day):
 layers=[];sources=[]
 for ch in ('B02','B03','B04','B08'):
  p,=Path('opt').glob('S2*202307'+day+'T*_'+ch+'.json')
  m,x=chip(p)
  layers.append(x.ravel());sources.append(m)
 return np.stack(layers,axis=1),sources
def standard(x,idx):
 v=x[idx].mean(axis=0);sd=x[idx].std(axis=0)
 assert np.all(sd>0.)
 return (x-v)/sd
def assign(x,train,bins):
 k=np.zeros(len(x),dtype=int)
 for v in x.T:
  q=np.quantile(v[train],np.arange(1,bins)/bins)
  k=k*bins+np.searchsorted(q,v,side='right')
 return k
def mean(y,key,select,n):
 cnt=np.bincount(key[select],minlength=n)
 s=np.stack([np.bincount(key[select],v[select],minlength=n) for v in y.T],axis=1)
 m=s/np.maximum(cnt,1)[:,None]
 return m,cnt
def summary(r,e,k,mask,n):
 ix=np.flatnonzero(mask)
 aq,cnt=mean(r,k,ix,n)
 av,_=mean(e[:,None],k,ix,n)
 valid=cnt>0
 frac=float(np.average((av[:,0]-e[mask].mean())**2,weights=cnt)/np.var(e[mask]))
 signed=float(np.max(abs(aq[valid])))
 return dict(groups=int(valid.sum()),min_group=int(cnt[valid].min()),max_abs_group_mean_signed=signed,
   mae_by_channel=np.mean(abs(r[mask]),axis=0).tolist(),mse_total=float(e[mask].mean()),
   min_group_mean_square=float(av[valid].min()),max_group_mean_square=float(av[valid].max()),
   share_square_variance_between_groups=frac,group_over_100=int((cnt>=100).sum()),
   mean_square_over_100=[float(v) for v in np.quantile(av[cnt>=100,0],[0,.05,.5,.95,1])])
def direction(a,b,good,split,nb):
 n=nb**a.shape[1]
 assert np.isfinite(a[good]).all() and np.isfinite(b[good]).all()
 def fold(train,test):
  y=standard(b,train)
  k=assign(a,train,nb)
  fit,c=mean(y,k,train,n)
  missing=c==0
  fit[missing]=y[train].mean(axis=0)
  r=y-fit[k]
  e=(r**2).mean(axis=1)
  info=summary(r,e,k,test,n)
  info.update(training=int(train.sum()),testing=int(test.sum()),empty_fallback=int(missing[k[test]].sum()),
              baseline_mse=float(np.mean(y[test]**2)),r2=float(1-np.mean(e[test])/np.mean(y[test]**2)))
  return e,info
 e,inside=fold(good,good)
 assert inside['max_abs_group_mean_signed']<1.e-9
 v=np.full(len(a),np.nan)
 checks=[]
 for i in (0,1):
  sub=good&(split==i)
  d,h=fold(good&~sub,sub)
  v[sub]=d[sub]
  checks.append(h)
 e[~good]=np.nan
 return e,v,dict(in_sample=inside,holdout=checks)
def areas(x,layout):
 out={}
 for site in ('east','west'):
  readings=[metric(x,z[site]) for z in layout]
  # metric() uses generic medians. Here no variable except VV is in decibels.
  a=[z['contrast_db'] for z in readings]
  d=a[0];v=[s for s in a[1:] if s is not None]
  n=sum(x<d for x in v) if d is not None else None
  out[site]=dict(inside=readings[0]['median_in_db'],band=readings[0]['median_band_db'],contrast=d,controls=a[1:],
    beaten=n,valid=len(v),won=bool(d>0 and n*10>=9*len(v)) if d is not None and len(v)>=24 else None)
 return out
def main():
 p,=Path('rtc').glob('S1A*20230706T*_vv.json')
 radar,arr=chip(p)
 ok=np.isfinite(arr)&(arr>0.)
 arr[~ok]=np.nan
 vv=(10*np.log10(arr)).reshape((-1,1))
 # Crop boundary must not truncate shifts or bands. Cross-check masks with the original full RTC grid.
 layout=templates((32636,295870.,3240190.,200))[0]
 y,x=np.mgrid[:400,:400]
 folds=((x//20+y//20)%2).ravel()
 ref=areas(vv[:,0],layout)
 r=next(t for t in json.load(open('transfer_vv.json'))['records'] if t['id']==radar['id'])
 for s,v in ref.items():
  assert abs(v['contrast']-r[s]['target']['contrast_db'])<1e-10
  assert max(abs(w['contrast_db']-a) for w,a in zip(r[s]['controls'],v['controls']))<1.e-10
 result=dict(plan=digest(H/'hawara_followup.txt'),radar=radar,reference=ref,origin_corner_utm=[293870,3242190],
   units='Input VV in dB. Optical contrast in standardized values. Squared errors in standardized units per channel. Sum weights both directions equally.',
   grid='400 x 400 cells, 10 m. Ties at an optical or radar quantile enter the higher group. Group thresholds and channel scaling recomputed on training cells for each holdout.',
   days=[])
 for day in ('07','02','12'):
  opt,source=optical(day)
  for m in (3,4):
   rgb=opt[:,:m]
   good=ok.ravel()&(rgb>0).all(axis=1)&(rgb<65534).all(axis=1)
   ar,vr,h1=direction(rgb,vv,good,folds,8)
   ao,vo,h2=direction(vv,rgb,good,folds,32)
   z=standard(rgb,good);z[~good]=np.nan
   bands={nm:areas(a,layout) for nm,a in zip(['blue','green','red','nir'],z.T)}
   bands['optical_mean']=areas(z.mean(axis=1),layout)
   for nm,v in [('radar_error',ar),('optical_error',ao),('total_error',ar+ao),('test_radar_error',vr),('test_optical_error',vo),('test_total_error',vr+vo)]:
    bands[nm]=areas(v,layout)
   result['days'].append(dict(sources=source[:m],day=day,channels=m,valid=int(good.sum()),
     optical_to_radar=h1,radar_to_optical=h2,areas=bands))
   print(day,m,good.sum(),[round(q['in_sample']['share_square_variance_between_groups'],4) for q in (h1,h2)],flush=True)
   for k in ('optical_mean','total_error','test_total_error'):
    print(k,[(n,round(a['contrast'],4),a['beaten']) for n,a in bands[k].items()])
 Path('conditional.json').write_text(json.dumps(result,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':main()
