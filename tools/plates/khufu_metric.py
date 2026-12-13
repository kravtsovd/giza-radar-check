"""Freeze estimates before reading a separate transcription (issue 29).
Input movie URL in khufu_frames.py. No third-party image is part of the release.
"""
# retain the competing calibrations rather than fitting a scale per target.
from khufu_check import *
from khufu_views import MOV
import hashlib,json
def one(src):
 d=read(src+'_verify.json')
 axes=read(src+'_intervals.json')
 steps=read(src+'_stairs.json')
 a=read(src+'.json')
 m={} # The outline of occluded tooth roots is ill conditioned. Use outer tip planes.
 for key,q in d.items():
  r=np.array(q['par'])
  v=np.asarray(q['vertices'])
  sub=[j for j in q['edge_px'] if j[0] in CHECK or j[0]<250]
  box=dict(center_m=r[:3],size_m=r[3:6],angle_deg=r[6:],min_xyz_m=v.min(axis=0),max_xyz_m=v.max(axis=0),
       support=q['quality'],bounds=q['at_bound'],held_median_px=np.median([j[3] for j in sub]),
       held_fraction_within_4px=np.median([j[4] for j in sub]),held_edges=sub)
  if key in axes:
   w=axes[key]
   box.update(axis_ends_m=[w['minp'],w['maxp']],color_intervals=w['ranges'])
  m[key]=box
 ns,c,P=stackcams(src)
 s={}
 for name,o in steps.items():
  p=np.array(o['p'])
  use=[n for n,_,total,med,frac in o['error'] if frac>=.5]
  hold=[row for row in o['error'] if row[1]=='check']
  ang=[np.rad2deg(np.arctan2(r[0],LENGTH/2.-r[1])) for r,n in zip(c,ns) if n in use]
  span=max(abs((a-b+180)%360-180) for a in ang for b in ang)
  s[name]=dict(x_first_last_m=p[:2],width_m=p[2],floor_range_m=p[3:5],y_marks_m=p[5:12],treads_z_m=p[12:],
    slope_deg=np.rad2deg(np.arctan2(p[4]-p[3],np.hypot(p[1]-p[0],p[11]-p[5]))),
    support=dict(usable=len(use),held=sum(j[0] in use for j in hold),span=span),
    bounds=o['at_bound'],held_edges=hold)
 cbt={}
 for lab,bar,edge in [('front','north','min_xyz_m'),('rear','south','max_xyz_m')]:
  rows=[box for k,box in sorted(m.items()) if k.startswith(bar)]
  x=np.array([b['center_m'][0] for b in rows])
  wid=np.array([b['size_m'][0] for b in rows])
  u=np.array([b[edge][1] for b in rows])
  bar_face='min_xyz_m' if lab=='front' else 'max_xyz_m'
  cbt[lab]=dict(x_center_m=x,dx_m=np.diff(x),gap_m=np.diff(x)-(wid[:-1]+wid[1:])/2.,median_width_m=np.median(wid),
            tip_ys_m=u,median_end_m=np.median(u),to_midline_m=abs(np.median(u)-m['shaft']['center_m'][1]),
            to_near_face_m=abs(np.median(u)-m['shaft'][bar_face][1]),span_m=x[-1]-x[0]+(wid[-1]+wid[0])/2.)
 cbt['total_m']=cbt['rear']['median_end_m']-cbt['front']['median_end_m']
 cbt['center_distance_m']=m['cross']['center_m'][1]-m['shaft']['center_m'][1]
 cbt['nearest_gap_m']=m['cross']['min_xyz_m'][1]-max(cbt['rear']['tip_ys_m'])
 return dict(frame=dict(apex_m=a['apex_m'],diagnostics=a['diagnostics'],parameters=a['parameters']),
     objects=m,comb=cbt,stairs=s)
def clean(x):
 if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
 if isinstance(x,(float,np.floating)):return round(float(x),5)
 if isinstance(x,np.integer):return int(x)
 return x
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def summary():
 B=read('side.json')
 n,_,_=stackcams('free')
 u={int(k):q for s in ('free','side') for k,q in read(s+'.json')['all_views'].items()}
 cal={i:dict(P=q['P'],cam_base_units=q['camera'],map_hold_px=q['held_map_error'],fraction_under3=q['held3'],
    jpeg_sha256=sha('asset/%04d.jpg'%(i//2)),used=i in n) for i,q in sorted(u.items())}
 obj=dict(sha256=MOV,source="https://www.harmonicsar.com/The_Great_Pyramid.html",base_side_m=LENGTH,
 axes="x right as seen from the entrance. y inward from that side. z up from the base. No map rotation.",
 aliases="shaft means transverse spine, not an excavated shaft. north means front. south means rear.",
 visibility="Diagnostic only. At least 70 percent in frame and half of sampled outline within four pixels of a matching color edge. This includes occluders. Camera spans in degrees. First 30 views give 20 fitted and 10 checked. Side series uses the primary apex. Two irregular camera poses are excluded. Steps use a subset of side training views.",
 columns="held_edges for boxes: zero-based movie keyframe, total, in frame, median pixel error, fraction below 4 pixels. Stairs: frame, split, total, median pixel error, fraction below 4 pixels. Angle convention Euler xyz degrees. Bounds are zero-based.",
 bounds="A clipped parameter cannot establish an exact size. The narrow inclined treads have stepped and smooth components. Tooth lengths come from the front and rear tips to the spine, not the hidden root.",
 variants="free is primary. center holds the principal point at the frame center. aspect uses a pixel aspect prior. The side validation cameras are held fixed across these variants.",
 poses=cal,side_summary=B['diagnostics'],models={s:one(s) for s in ('free','center','aspect')})
 write('khufu_metric.json',clean(obj))
 print('khufu_metric.json',sha('khufu_metric.json'),flush=True)
if __name__=='__main__':summary()

