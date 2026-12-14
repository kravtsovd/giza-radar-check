"""Check a nominal right triangle and repeat channel selection at every site.
https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7693016106
Inputs: Spoleto JUdocRQ7NyQ at 2770 and 2772 s and views/lngs144/slides.json
Arm dimensions: https://www.annalsofgeophysics.eu/index.php/annals/article/download/3841/3905#page=4
Second vertex picks: views/laser147/evidence.json (spoleto_1920x1080).
"""
import argparse
import json
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image
from triangle import T, SRC, DST, BLUE, grid, stencil, inside, sparse, fixed

PLAN='https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7693016106'
T2=np.array([[1477.,580],[1543.,568],[1574.,609]])
BOX=np.array([1920.,1080.])
THUMB=np.array([1150.,647.])
def transfer(t):
    return DST[0]+(t-SRC[0])*(DST[1]-DST[0])/(SRC[1]-SRC[0])

def compare(a,points):
    # restrict all twelve variants to the very same sites before ranking.
    d=grid(BLUE)
    d=d[np.sum(d*d,1)>=48**2]
    variants=[]
    for mirror in (False,True):
        v=points.copy()
        if mirror:
            v[:,1]=2*DST[:,1].mean()-v[:,1]
        for k in (2,0):
            for width in (14,9,21):
                q=stencil(v,width,3)
                d=d[inside(q,BLUE,d)]
                variants.append((q,k,dict(mirrored=mirror,channel=['red',None,'blue'][k],rail=width)))
    loc=np.vstack(([0,0],d))
    s=[];results=[]
    for q,k,label in variants:
        b=sparse(a[:,:,k].copy(),q,loc)
        z=b.min(1)
        # Self included uniformly, then removed. The original site can compete at each moved site.
        tail=len(z)-1-np.searchsorted(np.sort(z),z-1.e-10,side='left')
        assert int(tail[0])==np.sum(z[1:]>=z[0]-1.e-10)
        s.append(tail)
        results.append(dict(**label,measured=b[0].tolist(),as_high=int(tail[0])))
    rank=np.array(s).min(axis=0)
    at=int(np.sum(rank[1:]<=rank[0]))
    return dict(eligible=len(d),versions=results,best=results[np.argmin(np.array(s)[:,0])],
                matched_or_better=at,matched_fraction=at/len(d))

def projection(slides,label):
    # Keep the endpoint convention of measure_slides.py and the centre convention of Pillow.
    cfg=slides['source_and_digitization']
    a=np.array(cfg['clean_box'][:2])
    b=np.array(cfg['zoom_box'][:2])
    n=(np.array(cfg['zoom_box'][2:])-b+1)//2
    _,sx,sy,i,j=slides['registration'][label]
    scale=(np.rint(n*[sx,sy])-1)/(n-1)
    slope,offset=np.array(slides['axes_affine_fits_slope_intercept']['clean']).T
    part=scale*slope
    bias=offset+(a+2*np.array([i,j]))*slope-b*part
    controls=np.reshape(cfg['zoom_oval_xyxy_px'],(2,2))
    target=slides['transferred_zoom_oval'][label]['min_max_units']
    assert np.max(abs(part*controls+bias-target))<.051
    return part*THUMB/BOX,bias+part*(.5*THUMB/BOX-.5)

def geometry(slides,what,pts):
    scale,bias=projection(slides,what)
    raw=transfer(pts)
    u=raw*scale+bias
    arms=u[[0,2]]-u[1]
    x,s,y=np.linalg.svd(arms)
    orient=x@y
    assert np.max(abs(orient.T@orient-np.eye(2)))<1.e-10
    mag=np.linalg.norm(arms,axis=1)
    vnorm=np.linalg.norm(arms[:,1])
    theta=np.rad2deg(np.arccos(arms[0]@arms[1]/np.prod(mag)))
    c=(DST.mean(0)*scale+bias)[1]
    big=slides['full_oval']['center_units'][1]
    choices={'small':1400./c,'large':1400./big,'free':90/s.mean()}
    record=dict(map_units_per_native_pixel=scale.tolist(),map_intercept=bias.tolist(),coordinates=u.tolist(),
        small_y=c,large_y=big,leg_lengths=mag.tolist(),middle_angle_deg=theta,
        singular_values=s.tolist(),axis_ratio=s[0]/s[1],
        implied_individual_m_per_unit=(90/mag).tolist(),vertical_norm=vnorm,
        max_m_per_y_unit=90/vnorm,max_m_per_equal_unit=90/s.max(),
        max_small_depth_vertical_only_m=90*c/vnorm,max_large_depth_vertical_only_m=90*big/vnorm,
        max_small_depth_equal_scale_m=90*c/s.max(),choices={})
    for source,k in choices.items():
        axes=orient*90/k
        v=raw.copy()
        v[[0,2]]=raw[1]+axes/scale
        check=k*(v[[0,2]]-v[1])*scale
        assert np.max(abs(check@check.T-np.eye(2)*90**2))<1.e-8
        record['choices'][source]=dict(m_per_unit=k,vertical_m=vnorm*k,excess_m=vnorm*k-90,
                     plan_projection_largest_m=s.max()*k,projected_vertices=v.tolist(),
                     rms_endpoint_shift=np.sqrt(np.mean(np.sum((axes-arms)**2,axis=1)))*k)
        # Optionally move each of the three illustration picks by e vertically in the most helpful direction.
        dy=abs((pts[[0,2]]-pts[1])[:,1])
        conversion=k*scale[1]*np.diff(DST[:,1])[0]/np.diff(SRC[:,1])[0]
        def residual(e):
            return np.linalg.norm(np.maximum(dy-2*e,0.))*conversion-90
        assert abs(residual(0.)-(vnorm*k-90))<1.e-9
        lo,hi=0.,100.
        for _ in range(52):
            mid=(lo+hi)/2
            if residual(mid)>0:
                lo=mid
            else:
                hi=mid
        record['choices'][source]['illustration_y_adjustment_pixels']=hi
    return record

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('first',type=Path)
    p.add_argument('next',type=Path)
    p.add_argument('slides',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    sr=json.loads(args.slides.read_bytes())['source_spoleto']
    out=dict(registration=PLAN,slides_sha256=hashlib.sha256(args.slides.read_bytes()).hexdigest(),
             scope='Conditional geometry and a transfer across drawings. No surveyed radar axis or physical signal recovery.',geometry={},frames={})
    for key,pts in [('first',T),('second',T2)]:
        for what in ('all','left','right','top','bottom'):
            summary=geometry(sr,what,pts)
            out['geometry'][key+'_'+what]=summary
            print(key,what,round(summary['small_y'],1),[round(x,2) for x in summary['leg_lengths']],round(summary['middle_angle_deg'],1),
                [round(summary['choices'][k]['vertical_m'],2)for k in ('small','large')],
                round(summary['max_small_depth_vertical_only_m'],2),round(summary['max_small_depth_equal_scale_m'],2))
    for t,path in [(2770,args.first),(2772,args.next)]:
        a=Image.open(path).convert('RGB')
        im=np.asarray(a,dtype='d')
        assert im.shape==(1080,1920,3)
        a.thumbnail((1150,650))
        assert list(a.size)==THUMB.tolist()
        r=compare(im,transfer(T))
        print(t,r['best'],r['matched_or_better'],r['eligible'])
        full=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  version_choice=r,red_nine=fixed(im[:,:,0].copy(),transfer(T),BLUE,9,1),right_triangle={})
        for name in ('first','second'):
            for mode in ('small','free','large'):
                pts=np.array(out['geometry'][name+'_all']['choices'][mode]['projected_vertices'])
                f=fixed(im[:,:,2].copy(),pts,BLUE,14,1)
                print(t,name,mode,[round(float(v['contrast']),3)for v in f['sides']],f['minimum']['at_least'],f['minimum']['total'])
                full['right_triangle'][name+'_'+mode]=f
        out['frames'][str(t)]=full
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main()

