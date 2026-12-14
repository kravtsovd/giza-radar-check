"""Recover the positions indicated by the southern connector labels in two published sections.
All inputs and the retrospective plan are listed in khufu_mark_plan.json and https://github.com/kravtsovd/giza-radar-check/issues/29#issuecomment-7675924249.
"""
# use the schematic's own dashed slopes for each panel. The paper does not state that its display pixels are square.
from khufu_maps import (np,Path,ArgumentParser,json,hashlib,sample,pdf,P,ROOT,itertools)
import section
from scipy.optimize import brentq
import math
PLAN=ROOT/'khufu_mark_plan.json'
assert hashlib.sha256(PLAN.read_bytes()).hexdigest()=='5ed0918f121ada956a84f40ba4b794b75956e3f71783cb0d23cda3f3b660c3e1'
Q=json.loads(PLAN.read_bytes())
B,H,L,D=230.4,146.6,126.086,5.892
FRAME_N=167.99535
FRAME_X=3.36259

def native(pt,spec):
    x,y,r,_=spec['crop']
    return np.array([x,y])-.5+(np.array(pt)+.5)*(r-x)/spec['width']

def place(pt,spec):
    x,y=pt
    b,h,king=(spec[k] for k in ('base','apex','king'))
    return dict(south_from_north_m=B*(spec['right']-x)/(spec['right']-spec['left']),
                height_m=H*(b-y)/(b-h),height_king_m=43*(b-y)/(b-king),
                tip_px=native(pt,spec).tolist(),scaled=list(pt))

def bounds(x):
    return [min(x),max(x)]

def locate(panel,s):
    tip,other=[np.array(s[key],float) for key in ('tip','other')]
    vec=(tip-other)/np.linalg.norm(tip-other)
    x,y=native(tip,s).round().astype(int)
    side=35
    yy,xx=np.mgrid[y-side:y+side+1,x-side:x+side+1]
    cx,cy,u,_=s['crop']
    px=(xx+.5-cx)*s['width']/(u-cx)-.5
    py=(yy+.5-cy)*s['width']/(u-cx)-.5
    dx,dy=px-tip[0],py-tip[1]
    r,g,b=panel[yy,xx].transpose(2,0,1)
    ok=((r>190)&(g>190)&(b<135)) if s['color']=='yellow' else (np.maximum.reduce([r,g,b])<75)
    area=ok & ((dx*dx+dy*dy)<=49) & (np.abs(dx*vec[1]-dy*vec[0])<=2)
    along=dx*vec[0]+dy*vec[1]
    end=area&(along>=np.max(along[area])-1.2)
    p=np.median(px[end]),np.median(py[end])
    found=place(p,s)
    alt=[]
    for ds in itertools.product([-8,8],repeat=4):
        v=s.copy()
        for key,d in zip(['base','apex','king'],ds[:3]):v[key]+=d
        alt.append(place((p[0],p[1]+ds[-1]),v))
    z=s['base']-90*(s['base']-s['apex'])/H
    mul=(z-p[1])/(p[1]-other[1])
    px90=p[0]+mul*(p[0]-other[0])
    s90=place([px90,z],s)['south_from_north_m']
    return dict(manual=place(tip,s),found=found,mask_width=int(area.sum()),mask_tip=int(end.sum()),
                stress={k:bounds([m[k] for m in alt]) for k in ['height_m','height_king_m']},
                leader_extension_for_90=mul,leader_at_90_south_m=s90,in_frame_at_90=bool(abs(s90-B/2)<=B*(1-90/H)/2),
                traced_height_from_top_m=H-found['height_m'])

def graphic(x,y,frm,entry,doc):
    si,sj,se,sf=P['bounds_xyxy_exclusive']['54']
    pi,pj,pe,pf=P['bounds_xyxy_exclusive']['24']
    a,b,c,d=entry['coeff']
    assert not entry['flip'] and entry['passing']
    sx=((x+.5-si)/(se-si)-b)/a
    sy=((y+.5-sj)/(sf-sj)-d)/c
    # Use the transform from the complete image pair, with unit centers converted back to the native left origin.
    i,j=sx*(pe-pi)-.5,sy*(pf-pj)-.5
    old=json.loads((ROOT/'section_results.json').read_bytes())['alignment']['shift_check']['dx_dy_overlay_px']
    (_,base),(center,apex),(right,_)=section.PLAN['pyramid']['ideal_vertices']
    left=section.PLAN['pyramid']['ideal_vertices'][0][0]
    overlay=[]
    for dx,dy in [[0,0],old]:
        px=i*1305/(pe-pi-1)+dx
        py=j*1065/(pf-pj-1)+dy+89
        overlay.append(dict(shift=[dx,dy],panel_a=[px,py],height_m=H*(base-py)/(base-apex),
                            south_from_north_m=B*(right-px)/(right-left)))
    ex=Q['points']['54']
    ux=ex['width']/(ex['crop'][2]-ex['crop'][0])
    mx=B/(ex['right']-ex['left'])*ux*(se-si)/(pe-pi)*a
    my=H/(ex['base']-ex['apex'])*ux*(sf-sj)/(pf-pj)*c
    half=B*(1-frm['height_m']/H)/2
    offset=frm['south_from_north_m']-B/2
    image=sample(doc,24)
    disk=section.clipped(image,section.PLAN['rectangles']['24'])
    # Distances are in the schematic. Positive horizontal distances point to the right, to the north.
    def scores(src):
        field,err=section.decode(disk,image,section.PLAN[src])
        mask=section.valid_mask(24,err)
        def summarize(k,r):
            center_i=i+k/mx
            il,ir=int(np.ceil(center_i-r/mx)),int(np.floor(center_i+r/mx))+1
            jl,jr=int(np.ceil(j-r/my)),int(np.floor(j+r/my))+1
            yy,xx=np.mgrid[jl:jr,il:ir]
            ring=((yy-j)*my)**2+((xx-center_i)*mx)**2<=r**2
            ix=ring&(yy>=0)&(xx>=0)&(yy<field.shape[0])&(xx<field.shape[1])
            ix=(yy[ix],xx[ix])
            valid=mask[ix]
            if valid.sum()<.5*ring.sum():return None
            z=field[ix][valid]
            return dict(n=int(len(z)),support=float(len(z)/ring.sum()),median=float(np.median(z)),p90=float(np.percentile(z,90)))
        slices=[]
        for r in (2,5,10):
            cur=summarize(0,r)
            # Controls use a 2 m grid fixed to the centerline. The disk centers, not the outer edges, must lie inside.
            peers={}
            for s in np.arange(-114,115,2):
                k=offset-s
                if abs(s)>half or abs(k)<=2*r:continue
                v=summarize(k,r)
                if v:peers[int(s)]=v
            points={}
            for kind in ('median','p90'):
                peer=[z[kind] for z in peers.values()]
                points[kind]=dict(control_median=float(np.median(peer)),
                    lower=int(sum(x<cur[kind] for x in peer)) if cur else None,
                    higher=int(sum(x>cur[kind] for x in peer)) if cur else None)
            slices.append(dict(radius_m=r,local=cur,controls=len(peers),summary=points,centers=peers))
        xy=int(round(j)),int(round(i))
        return dict(point=float(field[xy]) if mask[xy] else None,distance=float(err[xy]),radii=slices)
    return dict(relative=[i,j],panel_b=[pi+i,pj+j],overlay=overlay,metric_step=[mx,my],
                primary=scores('bar'),secondary=scores('bar2'))

def slopes(s,t):
    cot=lambda x:1/math.tan(math.radians(x))
    fn=lambda u:20*cot(u)+80*cot(u+s)+(H-100)*cot(u+s+t)-B/2
    x=brentq(fn,22,68)
    assert abs(fn(x))<1e-6
    def width(z):
        return 2*(max(0.,20-z)*cot(x)+max(0.,100-max(z,20))*cot(x+s)+max(0.,H-max(z,100))*cot(x+s+t))
    def ceiling(required):return brentq(lambda h:width(h)-required,0,H)
    assert abs(width(0)-B)<1e-6
    return dict(changes=[s,t],angles=[x,x+s,x+s+t],width90=width(90),width81=width(81),width100=width(100),
        diagonal_length90=math.sqrt(2)*width(90)-D,highest_z=ceiling(L),
        highest_z_at_film_center=ceiling(max(L+2*abs(FRAME_X),D+2*abs(FRAME_N-B/2))),
        highest_z_centered_diagonal=ceiling((L+D)/math.sqrt(2)),needed_face_m_each=(L-width(90))/2)

def run(source,out):
    assert hashlib.sha256(source.read_bytes()).hexdigest()==P['sha256']
    earlier=ROOT/'khufu_window.json'
    assert hashlib.sha256(earlier.read_bytes()).hexdigest()=='d692cddf1b4e981944fd069d12858470b24682ab9cc6be9f954767ec4021c751'
    link=next(x for x in json.loads(earlier.read_bytes())['rows'] if x['first']==24 and x['second']==54)
    with pdf.open(source) as doc:
        result={k:locate(sample(doc,int(k)),s) for k,s in Q['points'].items()}
        print(result)
        frm=result['54']['found']
        ref=graphic(*frm['tip_px'],frm,link['selected'],doc)
    scenarios=[slopes(0,0)]+[slopes(k,l) for k,l in itertools.product([-14.5,14.5],[-6,6])]
    for lab in ['primary','secondary']:
        print(lab,ref[lab]['point'])
        for m in ref[lab]['radii']:print(m['radius_m'],m['local'],m['controls'],m['summary'])
    note=dict(plan=hashlib.sha256(PLAN.read_bytes()).hexdigest(),measurements=result,linked_24=ref,shapes=scenarios)
    out.write_text(json.dumps(note,indent=1,allow_nan=False)+'\n')

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('out',type=Path)
    run(**vars(cli.parse_args()))

