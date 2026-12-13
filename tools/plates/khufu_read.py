"""Compare the 40 printed dimensions with the locked estimates, with ambiguous cases visible.
Source: https://arxiv.org/html/2208.00811v1#S7.SS17 (51-53) and
https://www.mdpi.com/2072-4292/14/20/5231 (57-59), sections 5.4, 5.5, 5.19, 6.1.
A graphic check, not independent field evidence. See issue 29 for timing and limits.
"""
# match arrow endpoints explicitly. Do not score other plausible spans.
from pathlib import Path
import hashlib,math,json
HERE=Path(__file__).resolve().parent
LOCK='4b67582d35822ad3cfad083c7885416edc7b0b594489c0042437499a8c3bc434'
PLATES={
 'Cad_con_Misure_6.jpeg':'200c431049d694d8bae38a939227b653703edcc68576da888f5b0291dbd59698',
 'Cad_con_Misure_5.jpeg':'728be301198f7aa8ba03a3fae9f6e62ef7d59a7ca1d1b5a02750ec4ddc705004',
 'Cad_con_Misure_3.jpeg':'7930bd6bda45a50812b4a49820b5aa442857615bd41ee6f1fe0e3fbb89099f77'}
def table(model):
 O=model['objects']
 def size(name,i):return O[name]['size_m'][i]
 def xL(k):return O[k]['min_xyz_m'][0]
 def xR(k):return O[k]['max_xyz_m'][0]
 def yF(k):return O[k]['min_xyz_m'][1]
 def yB(k):return O[k]['max_xyz_m'][1]
 def zB(k):return O[k]['min_xyz_m'][2]
 def zT(k):return O[k]['max_xyz_m'][2]
 out=[]
 def add(printed,label,parts='',est=None,why=''):
  names=parts.split()
  if not why and not all(O[k]['support']['projected_ok'] for k in names):why='Insufficient outline support'
  rec=dict(figure=fig,paper_m=printed,label=label,parts=names,score=not why,note=why)
  if est is not None:rec.update(movie_m=est,difference_m=est-printed,fraction=(est-printed)/printed)
  if not why:
   assert est is not None and names
   rec.update(tolerance_m=max(3.,.1*printed),agrees=abs(est-printed)<=max(3.,.1*printed))
  out.append(rec)
 fig=57
 add(126.086,'South connector length','high',size('high',0))
 add(5.892,'South connector width in plan','high',size('high',1))
 add(3.542,'Junction at connector',why='Cannot resolve the ends of the short central line')
 add(2.146,'Blue line width',why='No isolated fit for that narrow connector')
 add(6.312,'Left rear green block length','green_l_rear',size('green_l_rear',1))
 add(4.088,'Right rear green block width','green_r_rear',size('green_r_rear',0))
 add(28.336,'Orange outside width','orange_l orange_r',xR('orange_r')-xL('orange_l'))
 add(2.456,'Left orange rail width','orange_l',size('orange_l',0))
 add(32.192,'Orange outside length','orange_front orange_back',yB('orange_back')-yF('orange_front'),'Transverse rail thickness reached fit limits')
 add(35.63,'Orange junction span','green_l_high green_r_high',xR('green_r_high')-xL('green_l_high'),'Leader reaches a black extension past the green block')
 add(6.926,'Left green block at junction, length','green_l_high',size('green_l_high',1))
 add(4.172,'Right green block at junction, width','green_r_high',size('green_r_high',0))
 add(39.832,'Orange to slab','orange_front green',yF('orange_front')-yB('green'),'Front rail thickness reached a fit limit')
 add(39.744,'Right orange to slab','orange_front green',yF('orange_front')-yB('green'),'Endpoint at side junction is uncertain')
 add(6.46,'Right green block midway, length','green_r_low',size('green_r_low',1))
 add(22.914,'Broad green slab depth from above','green',size('green',1))
 add(56.772,'Broad green slab width','green',size('green',0))
 fig=58
 add(3.178,'Orange height','orange_l',size('orange_l',2),'Side projection includes rail and end cap')
 add(72.49,'Orange back to green slab','orange_back green',yB('orange_back')-yB('green'),'Back rail thickness reached a fit limit')
 add(23.498,'Broad green slab depth from side','green',size('green',1))
 add(9.43,'Broad green slab vertical thickness','green',size('green',2))
 add(39.826,'Horizontal span of gallery','gallery',yB('gallery')-yF('gallery'),'Gallery azimuth and width reached fit limits')
 add(43.932,'Yellow connection',why='No reliable separate fit for the endpoints')
 add(15.372,'Dark blue block length',why='No separate fit for the object')
 add(5.742,'Dark blue block height',why='No separate fit for the object')
 add(31.344,'Green to dark blue block',why='No separate fit for the second endpoint')
 add(5.14,'Red block width in side view','red',size('red',1))
 add(8.252,'Queen level to red bottom','center_mid red',zB('center_mid')-zB('red'),'Red thickness reached a fit limit. Level ambiguous')
 add(6.562,'Rear black block width in side view','rear_low',size('rear_low',1))
 add(6.346,'Rear black block height','rear_low',size('rear_low',2))
 add(53.794,'Rear face of black to rear face of red','rear_low red',yB('rear_low')-yB('red'))
 add(15.876,'Red to descending branch',why='No estimate of the upright junction')
 add(44.33,'Red to bottom line','red center_low',zT('red')-O['center_low']['center_m'][2],'Bottom branch distinct from the room and red height clipped')
 fig=59
 add(288.066,'Long crossbar length','cross',size('cross',0))
 add(7.174,'Long crossbar width in plan','cross',size('cross',1))
 add(170.522,'Lead lines inside two landings','shaft',size('shaft',0),'Spine length is only a proxy for these endpoints')
 add(19.838,'Left landing width',why='Separate cap at the stair foot was not fitted')
 add(11.334,'Comb spine width in plan','shaft',size('shaft',1))
 add(33.376,'Clear center gap of front teeth','north3 north4',model['comb']['front']['gap_m'][2])
 add(8.918,'Leftmost front tooth width','north1',size('north1',0))
 assert len(out)==40
 return out
def text_claims(m):
 high=m["objects"]["high"]
 h=high['center_m'][2]
 # For an ideal square pyramid the section parallel to the base is similar to the base.
 # The original authors separately discuss nonplanar faces. This calculation concerns the drawn frame.
 s=230.4
 apex=m["frame"]["apex_m"][2]
 def width(H,z):return s*(1-z/H)
 def max_height(H,length):return H*(1-length/s)
 b={"apex":apex,"beam_center_m":h,"beam_low_m":high["min_xyz_m"][2],"beam_high_m":high["max_xyz_m"][2],
    "minus_90_m":h-90,"relative_error":h/90-1,"fraction_apex":h/apex,"z_if_half":apex/2,
    "would_need_base_for_90_m":s*90./h,"would_need_apex_m":apex*90./h,
    "width_90_at_fitted_height":width(apex,90.),"width_90_at_146_6":width(146.6,90.),
    "width_81_at_146_6":width(146.6,81.),"min_length_90_percent":.9*126.086,
    "limit_east_west_m_at_146_6":max_height(146.6,126.086),
    "limit_azimuth_from_east_west_with_tolerance_deg":math.degrees(math.acos(width(146.6,81.)/(.9*126.086))),
    "limit_east_west_m_movie":max_height(apex,high["size_m"][0]),
    "offset_if_origin_near_subterranean_center":h-m["objects"]["center_low"]["center_m"][2]}
 steps={}
 for k,r in m['stairs'].items():
  run=math.hypot(r['x_first_last_m'][1]-r['x_first_last_m'][0],r['y_marks_m'][-1]-r['y_marks_m'][0])
  rise=r["treads_z_m"][-1]
  steps[k]=dict(run=run,rise_from_base=rise,angle_floor_deg=r["slope_deg"],
   whole_run_angle_deg=math.degrees(math.atan2(rise,run)),approx_slope_percent=100*rise/run,
   rise_required_42deg=run*math.tan(math.radians(42.)),run_required_42deg=rise/math.tan(math.radians(42.)),
   support=r["support"])
 b['stairs']=steps
 return b
def run():
 raw=(HERE/'khufu_metric.json').read_bytes()
 assert hashlib.sha256(raw).hexdigest()==LOCK
 data=json.loads(raw)
 out={}
 for name,m in data['models'].items():
  records=table(m)
  scored=[q for q in records if q['score']]
  sizes=[q for q in scored if q['paper_m']>=30.]
  out[name]=dict(text=text_claims(m),read=records,n=len(scored),agree=sum(q["agrees"] for q in scored),
   long_count=len(sizes),long_agree=sum(q['agrees'] for q in sizes))
  print(name,out[name]['agree'],len(scored),out[name]['long_agree'],len(sizes),[(a['paper_m'],round(a['movie_m'],2)) for a in scored if not a['agrees']])
 r=dict(preprint="https://arxiv.org/html/2208.00811v1#S7.SS17",
   article='https://www.mdpi.com/2072-4292/14/20/5231',
   figures_sha256=PLATES,
   commitment="https://github.com/kravtsovd/giza-radar-check/issues/29#issuecomment-7673972524",
   lock_sha256=LOCK,models=out,
   scope="Post-lock correspondence judgement. Dimensions sharing a shape are dependent. Use the larger of 3 m or 10% of the print. Text is a separate comparison. Take elevation above the nominal base. The width bound assumes the drawing's straight frame sides and a transverse bar.")
 Path('khufu_read.json').write_text(json.dumps(r,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':run()

