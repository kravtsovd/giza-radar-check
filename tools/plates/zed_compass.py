"""Check where one rendered SAR pattern was placed on two different sections.
Before comparison https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7681414432
Inputs from zed_projector.get28 and page 41 of Napoli_2023_pyramidion.pdf.
The upper fit cannot be interpreted as independent of viewing the whole slide.
"""
# A shared color patch is not an independent survey on either axis.
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates,distance_transform_edt
from scipy.optimize import least_squares


def chroma(a):
    r,g,b=a.astype(float).transpose(2,0,1)
    return np.stack([r-b,g-.5*(r+b)])


def normal(v):
    c=v-v.mean(-1,keepdims=True)
    return c/np.sqrt(np.maximum(1e-8,(c*c).sum(-1,keepdims=True)))


def address(p,x,y,fx,fy):
    cx,cy,sx,sy=p
    return (y-cy)*fy/sy+279.5,(x-cx)*fx/sx+220.5


def regress(rgb,overlay,alpha):
    panel=chroma(rgb[21:581,930:1372])
    target=chroma(overlay)
    marked=distance_transform_edt(alpha>245)
    h,w=overlay.shape[:2]
    y,x=np.mgrid[:h,:w]
    usable=(marked>7)&(x>8)&(y>8)&(x<w-12)&(y<h-8)
    top=y<.6*h
    def sample(mask,step):
        take=mask&usable&(x%step==0)&(y%step==0)
        return y[take],x[take]
    first=sample(top,10)
    fine=sample(top,4)
    train=sample(top,1)
    test=sample(~top,1)
    tar=gaussian_filter(target,(0,2,2))
    det=tar-gaussian_filter(target,(0,10,10))
    base=gaussian_filter(panel[0],1.50)
    results=[]
    for fx,fy in [(1,1),(-1,1),(1,-1),(-1,-1)]:
        def gap(arg,pix):
            y1,x1=pix
            y2,x2=address(arg,x1,y1,fx,fy)
            z=map_coordinates(base,[y2,x2],mode='nearest',order=1)
            return normal(z)-normal(tar[0,y1,x1])
        # The center may be offset because the slide clips a part of the original field.
        guesses=[]
        for x0 in (105,160,220,280,340,400,455):
            for y0 in (325,375,425):
                for s in (1.13,1.35,1.60):
                    seed=[x0,y0,s,s]
                    guesses.append((float((gap(seed,first)**2).sum()),seed))
        opts=[]
        for _,seed in sorted(guesses)[:3]:
            fit=least_squares(gap,seed,args=(fine,),bounds=([50,275,.95,1.0],[505,480,1.9,1.9]),x_scale='jac',max_nfev=75)
            opts.append((fit.cost,fit.x))
        p=min(opts,key=lambda e:e[0])[1]
        sm=gaussian_filter(panel,(0,2/p[3],2/p[2]))
        details=sm-gaussian_filter(panel,(0,10/p[3],10/p[2]))
        def score(pix,dx=0,dy=0):
            y1,x1=pix
            y2,x2=address(p,x1+dx,y1+dy,fx,fy)
            good=(x2>=0)&(x2<=441)&(y2>=0)&(y2<=559)
            def score_pair(a,b):
                v=np.asarray([map_coordinates(a0,[y2,x2],mode='nearest',order=1) for a0 in a])
                t=b[:,y1,x1]
                both=(normal(v)*normal(t)).sum(1).tolist()
                inside=(normal(v[:,good])*normal(t[:,good])).sum(1).tolist()
                return dict(all=both,overlap=inside)
            values=score_pair(sm,tar);residual=score_pair(details,det)
            return dict(n=int(len(x2)),inside=int(good.sum()),colors=values,detail=residual,
                        passed=bool(min(values['all'])>.90 and min(residual['all'])>.60))
        results.append(dict(sign_x=fx,sign_y=fy,center_scale=p.tolist(),fit=score(train),withheld=score(test),
                      perturbations=[dict(dx=dx,dy=dy,**score(test,dx,dy)) for dx,dy in
                        ((-30,0),(30,0),(0,-30),(0,30))] if fx==1 and fy==1 else []))
    return results


def drawing(rgb,overlay):
    # Independent landmarks on the outlines of the west-east drawing (W on left).
    # Plot residuals are near-achromatic at the pixel scale even under the color field.
    a=rgb.astype(float).mean(2)
    b=overlay.astype(float).mean(2)
    def detail(x):
        y=x-gaussian_filter(x,2)
        return np.clip(y/np.maximum(1.,np.sqrt(gaussian_filter(y*y,4))),-4,4)
    src,dst=detail(a),detail(b)
    def registration(box,p0):
        x0,x1,y0,y1=box
        y,x=np.mgrid[y0:y1,x0:x1]
        orig=normal(src[y,x].ravel())
        def score(p):
            dx,dy,sx,sy=p
            tx=x+dx+(x-150)*(sx-1)
            ty=y+dy+(y-300)*(sy-1)
            observed=map_coordinates(dst,[ty,tx],order=1)
            return normal(observed.ravel())
        def loss(p):return score(p)-orig
        def sim(p):return float((orig*score(p)).sum())
        fit=least_squares(loss,p0,x_scale='jac',bounds=([22,120,.965,.965],[36,137,1.035,1.035]))
        g=fit.x
        return dict(box=box,dx_dy_sx_sy=g.tolist(),r=sim(g),nearby={str(d):sim(g+[d,0.,0.,0.]) for d in [-3,3]},
                    same_integer=sim([29,129,1,1]))
    return [registration(box,[29,128,1,1]) for box in [[40,243,40,390],[42,242,396,533],[65,236,402,455],
                  [355,515,30,192],[353,515,200,396],[350,507,400,535]]]

def geometry(colors):
    # Reuse the surveyed ruler and already published peak choices without a second fit to the gaps.
    import zed_test as z
    from itertools import product
    directory=Path(__file__).parent
    old=json.loads((directory/'zed_paper.json').read_text())['fig28'][0]['by_sigma'][0]
    targets=json.loads((directory/'zed_test.json').read_text())['cuts']
    cx,cy,sx,sy=colors[0]['center_scale']
    bands={k:np.array(targets[k]['bands_m']) for k in ['east','west']}
    # Pixel coordinates of inner wall edges on the two different drawings, left to right.
    oldlo,oldhi=446,554
    ewlo,ewhi=91,300
    ew=(412.78+412.53)*.0254/2
    ns=(206.43+206.16)*.0254/2
    def projection(f0=527,c0=406,f1=649,c1=529,offset=9):
        def vertical(yy):
            return [(f0+offset-yy)*z.HEIGHT/(f0-c0),(f1-cy-(yy-300.5)*sy)*z.HEIGHT/(f1-c1)]
        peaks,dips=[np.array([vertical(y) for y in ys]) for ys in old['extrema']]
        bounds=[]
        for p in [0,1]:
            pair=[np.sort(peaks[:,p]),np.sort(dips[:,p])]
            bounds.append({name:z.membership(layer,pair,0.,False)['counts'] for name,layer in bands.items()})
        return dict(peaks_z_m=peaks.tolist(),dips_z_m=dips.tolist(),hits_stone_then_gap=bounds,
                    one_meter_z_ratio=sy*(f0-c0)/(f1-c1),
                    same_patch_old_floor_height_on_new_m=vertical(f0+offset)[1],
                    same_patch_old_ceiling_height_on_new_m=vertical(c0+offset)[1])
    angles=projection()
    hand=np.array([[lo,hi,projection(527+a,406+b,649+c,529+d,9+e)['one_meter_z_ratio']]
                   for a,b,c,d,e in product([-2,2],[-2,2],[-2,2],[-2,2],[-1,1])
                   for lo,hi in [(a,c)]])
    xr=[sx*(oldhi-oldlo+u)*ew/((ewhi-ewlo+v)*ns) for u,v in product([-4,4],repeat=2)]
    yerr=np.array([np.array(projection(527+a,406+b,649+c,529+d,9+e)['peaks_z_m'])
                  for a,b,c,d,e in product([-2,2],[-2,2],[-2,2],[-2,2],[-1,1])])
    shifts=yerr[:,:,1]-yerr[:,:,0]
    patchX=[cx+(x+683-1150.5)*sx for x in [oldlo,oldhi]]
    return dict(picks='Figure 28a shows N to the right in the main colored strip. Add 683,9 to use 28b. The lecture places that strip over the W-E drawing. Both have the same floor-to-ceiling ruler. Outer edges of other panels may extend beyond the slide.',
           paper_SN=[oldlo,oldhi,406,527],slide_WE=[ewlo,ewhi,529,649],paper_to_clean_panel=[683,9],
           room_m=[ns,ew,z.HEIGHT],heights_source='zed_paper.json central 60 percent. Keep exactly its extrema in 28b for the new plot. No resmoothing. Column 0 is paper. Column 1 is slide.',
           common_peak_rows_28b=old['extrema'][0],common_dip_rows_28b=old['extrema'][1],
           old_wall_pixels_on_new=patchX,meters_sn_on_paper=ns,meters_ew_on_slide=(patchX[1]-patchX[0])*ew/(ewhi-ewlo),
           horizontal_ratio=(patchX[1]-patchX[0])*ew/((ewhi-ewlo)*ns),
           vertical=angles,stress=dict(description='All ends of a two-pixel error at each wall and height mark plus one pixel on the published vertical panel offset. Keep the color fit fixed. Envelopes only.',
               x_ratio=[min(xr),max(xr)],z_ratio=[hand[:,2].min(),hand[:,2].max()],
               peak_shift_m=np.stack((shifts.min(0),shifts.max(0)),axis=1).tolist()),
           limit='The 2026 drawings give vertical boundaries near the east and west faces. They are two separate readings, not a full along-room model. The transferred strip is not a new spatial observation.')


def run(paper,slides):
    import zed_projector as cam
    import napoli_sources as ns
    import zed_texture
    pic=cam.get28(paper)
    overlay,alpha=ns.arrays(slides,[252,255])
    colors=regress(pic,overlay,alpha)
    return dict(plan='https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7681414432',
         source=[cam.PAPER,ns.PDF+'#page=41',ns.LECTURE,'https://pdfs.petrieproject.com/cu31924012038927.pdf#page=123',
                 'https://pes.ff.cuni.cz/wp-content/uploads/sites/13/2026/11/PES_XXXVII_2026_web.pdf#page=106'],
         inputs=[cam.PAPER_SHA,ns.DOCUMENT],rgb=[cam.PIXELS,ns.COLORS[252]],native_xref=[219,252,255],
         conditions='Background is fitted on drawing detail separately from the colors. The fit region for the field is the top 60 percent. Fields use a 2 pixel blur and the difference from a 10 pixel blur, on the new display. The initial 1.50 pixel blur is at source scale during fitting. Channel order R-B, G-(R+B)/2. All uses nearest-edge extension at clipped edges. Overlap uses only coordinates in the source.',
         texture=zed_texture.check(pic,overlay),graphics=drawing(pic,overlay),field=colors,geometry=geometry(colors),
         limit='The slide is described as a SAR view. It does not give a new pass ID. The placements cannot both be independent calibrated cuts of the two walls. They could be intended as illustrations of a single general location. They do not establish how the field was originally generated.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('paper',type=Path)
    p.add_argument('slides',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    out=run(args.paper,args.slides)
    args.out.write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    print([r['withheld']['passed'] for r in out['field']])
