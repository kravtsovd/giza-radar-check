"""Apply the frozen geometry to historical descending and contemporaneous ascending VV and VH.
See hawara_followup.txt. Input sensors 2014-18. ASF query in hawara_opposite.py.
"""
# pair by time only. No area shift, direction or date is chosen by its brightness.
from hawara_transfer import H, D, digest, gridkey, templates, scene, masks, shifts, Counter, json,np,sys
from datetime import datetime
def read(f):
 return json.loads(f.read_bytes())
def dt(z):
 return datetime.fromisoformat(z['date'].replace('Z','+00:00'))
def describe(a,site):
 seen=[x[site] for x in a if x[site]['target']['contrast_db'] is not None]
 valid=[x for x in seen if x['eligible']]
 deltas=[x['target']['contrast_db'] for x in valid]
 wins=sum(u['passed'] for u in valid)
 return dict(total=len(a),observable=len(seen),eligible=len(valid),won=wins,
             positive=sum(x>0 for x in deltas),median_db=float(np.median(deltas)) if deltas else None,
             min_db=min(deltas,default=None),max_db=max(deltas,default=None),
             passes=wins*2>len(valid) if len(valid)>=8 else None)
def pairs(records,site):
 left=sorted([x for x in records if x['track']==167],key=dt)
 right=sorted([x for x in records if x['track']==58],key=dt)
 joined=[]
 for x in left:
  y=min(right,key=lambda y:abs(dt(x)-dt(y)))
  d=(dt(y)-dt(x)).total_seconds()/86400
  if abs(d)>6:continue
  a,b=x[site],y[site]
  joined.append(dict(descending=x['id'],ascending=y['id'],delta_days=d,
         d_db=a['target']['contrast_db'],a_db=b['target']['contrast_db'],
         win_d=a['passed'],win_a=b['passed'],valid=a['eligible'] and b['eligible']))
 valid=[u for u in joined if u['valid']]
 d=np.array([u['d_db'] for u in valid]);a=np.array([u['a_db'] for u in valid])
 return dict(records=joined,n=len(joined),eligible=len(valid),n_d=len(left),
    n_distinct_a=len(set(u['ascending'] for u in valid)),won_both=sum(u['win_d'] and u['win_a'] for u in valid),
    positive_both=int(np.sum((d>0)&(a>0))),
    med_d_db=float(np.median(d)) if len(d) else None,med_a_db=float(np.median(a)) if len(a) else None,
    med_diff_d_a_db=float(np.median(d-a)) if len(a) else None)
def summary(records):
 out={}
 for site in ('east','west'):
  by_year={}
  for tr in (167,58,169,60):
   for y in range(2014,2019):
    a=[x for x in records if x['track']==tr and int(x['date'][:4])==y]
    if a or (tr in (167,58) and y>=2016):by_year[f'{tr}_{y}']=describe(a,site)
  gates=[by_year[f'{tr}_{y}']['passes'] for tr in (167,58) for y in (2016,2017,2018)]
  out[site]=dict(by_year=by_year,gates=gates,
      rule='coverage gap' if None in gates else 'passes' if all(gates) else 'fails',
      matched_pairs=pairs(records,site),track={str(t):describe([x for x in records if x['track']==t],site) for t in (167,58)})
 return out
def evaluate(band):
 afile=D/'opposite.json'
 nasa=[t for t in read(afile)['records'] if t['processingLevel'] in ('GRD_HD','GRD_HS')]
 desc={q['sceneName'][:62]:q for q in nasa}
 cat=[p for y in range(2014,2019) for p in read(D/f'early{y}.json')['features'] if (p['properties']['sat:orbit_state']=='descending' or p['properties']['sat:relative_orbit']!=131)]
 assert len(cat)==300 and len({(x['properties']['sat:relative_orbit'],x['properties']['datetime'][:10]) for x in cat})==len(cat)
 cross=[dict(id=p['id'],track=p['properties']['sat:relative_orbit'],asf_number=desc.get(p['id'][:62],{}).get('pathNumber')) for p in cat if p['properties']['sat:orbit_state']=='descending']
 missing_asf=[p['sceneName'] for k,p in desc.items() if k not in {c['id'][:62] for c in cross}]
 records=[];cache={};missing=[]
 for p in cat:
  if band not in p['assets']:continue
  f=D/'rtc'/(p['id']+'_'+band+'.json')
  if not f.exists():missing.append(p['id']);continue
  r=read(f);fp=f.with_suffix('.npy')
  assert r['id']==p['id'] and r['source']==p['assets'][band]['href'] and r['band']==band
  assert r['track']==p['properties']['sat:relative_orbit'] and r['date']==p['properties']['datetime']
  assert digest(fp)==r['sha256']
  vals=np.load(fp,allow_pickle=False)
  key=gridkey(r)
  if key not in cache:cache[key]=templates(key)
  assert vals.shape==(key[-1]*2,)*2
  records.append(scene(r,vals,cache[key]))
 s=summary(records)
 result=dict(band=band,polygon_sha256=digest(masks),settings_sha256=digest(H/'hawara_followup.txt'),
   primary_sha256=digest(H/'hawara_design.txt'),asf_sha256=digest(afile),track_check=cross,only_asf=missing_asf,missing=missing,
   shifts_east_north_m=shifts[1:],summary=s,records=records)
 file=D/('historic_'+band+'.json')
 file.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
 print(band,len(records),len(missing),sum(u['track']!=u['asf_number'] for u in cross),len(missing_asf),digest(file))
 for site in ('east','west'):
  t=s[site]
  print(site,t['rule'],t['gates'])
  for y,u in t['by_year'].items():print(y,u['won'],u['eligible'],u['total'],round(u['median_db'],3) if u['median_db'] is not None else '-')
  print('pairs',{k:v for k,v in t['matched_pairs'].items() if k!='records'})
if __name__=='__main__':evaluate(sys.argv[1])
