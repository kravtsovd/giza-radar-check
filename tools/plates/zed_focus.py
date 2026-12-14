"""Decode the native color table on p43 and check the p44 overlay against that field.
This is a figure audit. The plotted quantity and units are not stated.
The drawing includes an arrow N pointing right. The SAR graphic on p41 is separate.
https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7681284878
"""
# The source color bar has 256 distinct rows. Recover cells by their native runs.
import json
import argparse
import hashlib
import numpy as np
from pathlib import Path
import napoli_sources as ns


def recover(a):
    a=a.astype(int)
    roi=a[35:764,45:666]
    xc=(np.diff(a[50:740,45:666],axis=1)!=0).any(axis=2).sum(0)
    yr=(np.diff(a[35:764,58:650],axis=0)!=0).any(axis=2).sum(1)
    c=np.r_[0,np.where(xc>50)[0]+1,621]
    r=np.r_[0,np.where(yr>50)[0]+1,729]
    u=np.median(a[35:764,684:697],axis=1).astype(np.int32)
    pal=u[np.r_[True,np.any(np.diff(u,axis=0)!=0,axis=1)]][::-1]
    assert len(r)==len(c)==207 and len(pal)==len(np.unique(pal,axis=0))==256
    colors,inverse,count=np.unique(roi.reshape(-1,3),axis=0,return_inverse=True,return_counts=True)
    d=((colors[:,None]-pal[None,:])**2).sum(2)
    cat=d.argmin(1)[inverse].reshape(roi.shape[:2])
    good=d.min(1)[inverse].reshape(roi.shape[:2])<=2
    assert np.all(np.sum(d<=2,axis=1)<=1)
    bins=np.repeat(np.arange(206),np.diff(r))[:,None]*206+np.repeat(np.arange(206),np.diff(c))
    lo=np.full(206**2,256,dtype=int)
    hi=np.full(206**2,-1,dtype=int)
    np.minimum.at(lo,bins[good],cat[good])
    np.maximum.at(hi,bins[good],cat[good])
    assert np.array_equal(lo,hi) and np.all(hi>=0)
    h=hi.reshape(206,206)
    ticks=np.where(np.any(a[35:764,704]!=a[35:764,690],axis=1))[0]+35
    assert ticks.tolist()==[43,128,213,298,384,469,554,639,725]
    labels=np.arange(35,-6,-5)
    slope,offset=np.polyfit(ticks,labels,1)
    table=offset+slope*np.array([np.where((u==color).all(1))[0].mean()+35 for color in pal])
    report=dict(canvas=list(a.shape),shape=list(h.shape),n=int(h.size),x_pixel_edges=(c+45).tolist(),y_pixel_edges=(r+35).tolist(),
        native_breaks='Count boundaries with over 50 changes. No value assigned to a cell without consistent support. A tick can obscure the center of a cell.',
        threshold_stress={k:[int((xc>k).sum()+1),int((yr>k).sum()+1)] for k in [20,30,50,70,100]},
        color_count=len(pal),visible_count=len(np.unique(h)),minimum_samples=int(np.bincount(bins[good]).min()),
        pixels=dict(valid=int(good.sum()),dropped=int((~good).sum()),exact=int(np.sum(d.min(1)[inverse]==0))),
        method='Accept only one palette match within squared RGB distance 2. Assert that every retained pixel for each cell gives the same index. Grid positions are one-based. Pixel coordinates are zero-based.',
        digest_u8=hashlib.sha256(h.astype(np.uint8).tobytes()).hexdigest(),
        ticks_y=ticks.tolist(),labels=labels.tolist(),tick_residual_max=float(abs(ticks*slope+offset-labels).max()),
        colorbar_sample={int(k):float(table[k]) for k in [0,128,180,183,188,200,255]},
        max_index=int(h.max()),max_at_row_col=(np.argwhere(h==h.max())+1).tolist(),
        min_at_row_col=(np.argwhere(h==h.min())+1).tolist(),
        axis=[dict(shift=int(s),reflection_axis_col=(207+s)/2,
              mean_absolute_index_error=float(np.abs(v-v[:,::-1]).mean())) for s in range(-6,6)
              for v in (h[:,max(s,0):206+min(s,0)],)])
    return h,c+45,r+35,report
def chroma(x):
    return np.stack((x[...,0]-x[...,2],x[...,1]-.5*(x[...,0]+x[...,2])),axis=0)

def unit(a):
    b=a-a.mean(1,keepdims=True)
    return b/np.sqrt((b*b).sum(1,keepdims=True))

def align(source,under):
    # The transparent overlay retains chroma in front of a mostly monochrome drawing.
    # Use only the top 2/3. The bounds allow for a displaced and stretched crop.
    from scipy.ndimage import gaussian_filter,map_coordinates
    from scipy.optimize import least_squares
    sx=chroma(source.astype(float))
    tx=chroma(under.astype(float))
    source_blur=gaussian_filter(sx,(0,1.45,2.4))
    target_blur=gaussian_filter(tx,(0,1.25,1.25))
    def sample(p,coords):
        x0,y0,w,h=p
        y,x=coords
        xy=np.array([34+(y-y0)*730/h,44+(x-x0)*622/w])
        return np.array([map_coordinates(z,xy,order=1) for z in source_blur])

    def patch(x1,x2,y1,y2,step):
        y,x=np.mgrid[y1:y2:step,x1:x2:step]
        return y.flatten(),x.flatten()

    def run(rect):
        tr=patch(*rect)
        val=patch(410,728,602,800,2)
        target=unit(target_blur[:,tr[0],tr[1]])
        def residual(p):return (unit(sample(p,tr))-target).ravel()*len(tr[0])**.5
        p=least_squares(residual,[405,181,327,626],loss='soft_l1',f_scale=.32,
                     bounds=([370,145,285,545],[440,215,370,705]),max_nfev=60).x
        def corr(c):return (unit(sample(p,c))*unit(target_blur[:,c[0],c[1]])).sum(1)
        return dict(fit_box_step=rect,xywh=p.tolist(),calibration=corr(tr).tolist(),holdout=corr(val).tolist())
    return [run(v) for v in [[410,728,190,594,2],[410,728,190,510,2],
             [415,720,215,565,2],[412,570,190,594,2],[570,726,190,594,2],[412,726,190,594,3]]]

def mapped(c,r,p):
    x,y,w,h=p
    return x+(((c[1:]+c[:-1]-1)*.5)-44)*w/622,y+(((r[1:]+r[:-1]-1)*.5)-34)*h/730

def runs(flag):
    return np.nonzero(np.diff(np.r_[0,flag,0]))[0].reshape(-1,2)

def sections(h,c,r,p,room,coffer):
    x,y=mapped(c,r,p)
    left,ceiling,right,floor=room
    south,rim,north,base=coffer
    flank=((x>left+8)&(x<left+32))|((x<right-8)&(x>right-32))
    core=(x>left+32)&(x<right-32)
    hits=[]
    for k,v in enumerate(h):
        if y[k]<ceiling or y[k]>=floor:continue
        b=np.median(v[flank])
        m=v[core].max()
        middle=x[(v==m)&core].mean()
        u,w=next((u,w) for u,w in runs(v>=.5*(m+b)) if x[u]<=middle<=x[w-1])
        near=(x[w-1]-x[u])+(x[-1]-x[0])/(len(x)-1)
        hits.append(dict(row=int(k+1),image_y=float(y[k]),max_index=int(m),at_x=float(middle),
            flank_median=float(b),width_px=float(near),in_coffer_y=bool(rim<=y[k]<base),
            left_half=float(x[u]),right_half=float(x[w-1]),
            coffer_position=float((middle-south)/(north-south)),
            segment_peak=[int(np.max(v[(x>=south+j*(north-south)/3)&(x<south+(j+1)*(north-south)/3)])) for j in range(3)]))
    return hits

def assess(h,c,r,p,room,coffer):
    x,y=mapped(c,r,p)
    top=h.max()
    m,n=np.where(h==top)
    hits=sections(h,c,r,p,room,coffer)
    pick=[i for i in hits if i['in_coffer_y']]
    bounds=lambda v:[float(f(v)) for f in (np.min,np.median,np.max)]
    meter=(206.43+206.16)*.0254/2/(room[2]-room[0])
    mid=.5*(coffer[0]+coffer[2])
    grid_x=p[2]/206*meter
    grid_z=p[3]/206*5.83819/(room[3]-room[1])
    return dict(ceiling_y=room[1],room_height=room[3]-room[1],peak_x=bounds(x[n]),peak_y=bounds(y[m]),
                above_ceiling_min_px=float(room[1]-max(y[m])),meters_per_grid_xy_if_drawing_literal=[grid_x,grid_z],
                room_rows=[hits[0]['row'],hits[-1]['row']],coffer_rows=[pick[0]['row'],pick[-1]['row']],
                y_over_x=p[3]/p[2],stretch_vs_unoverlaid=p[3]/p[2]*622/730,
                coffer_length_px=coffer[2]-coffer[0],peak_in_middle_third_rows=sum(1/3<v['coffer_position']<2/3 for v in pick),
                coffer_height_rows=len(pick),coffer_x=bounds([v['at_x'] for v in pick]),
                coffer_pos=bounds([v['coffer_position'] for v in pick]),
                coffer_middle_south_m=bounds([(mid-v['at_x'])*meter for v in pick]),
                from_inside_south_m=bounds([(v['at_x']-coffer[0])*meter-5.89*.0254 for v in pick]),
                global_max_in_room=int(h[np.ix_((y>=room[1])&(y<room[3]),(x>=room[0])&(x<room[2]))].max()),
                global_max_in_coffer=int(h[np.ix_((y>=coffer[1])&(y<coffer[3]),(x>=coffer[0])&(x<coffer[2]))].max()),
                coffer_peak_per_third=np.max([v['segment_peak'] for v in pick],axis=0).tolist(),
                coffer_band_width_px=bounds([v['width_px'] for v in pick]))


def measure(slide):
    raw,under=ns.arrays(slide,[268,273])
    h,c,r,source=recover(raw)
    fits=align(raw,under)
    room=[480,572,649,771]
    box=[533,740,609,771]
    main=fits[0]['xywh']
    tests=[assess(h,c,r,f['xywh'],room,box) for f in fits]
    # Do not treat the lecture drawing as a true survey. Perturb both wall and coffer endpoints.
    from itertools import product
    positions=[]
    for ff in fits:
        x,y=mapped(c,r,ff['xywh'])
        for ds,dn,dt,db in product([-2,2],repeat=4):
            s,_,n,_=box
            yl=(y>=box[1]+dt)&(y<box[3]+db)
            xi=(x>=s+ds)&(x<n+dn)
            z=h[yl][:,xi]
            peaks=(z==z.max(1,keepdims=True)).astype(int)
            xs=np.einsum('ij,j->i',peaks,x[xi])/peaks.sum(1)
            positions.extend(((xs-s-ds)/(n+dn-s-ds)).tolist())
    return dict(sources=[ns.PDF+'#page=43',ns.PDF+'#page=44','https://www.youtube.com/watch?v=oXF4Y6q8bX0&t=4335s',
                    'https://pdfs.petrieproject.com/cu31924012038927.pdf#page=124'],
             plan='https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7681284878',
             sha256=ns.DOCUMENT,source=source,registration=fits,measurements=tests,
             chambers_and_coffer_xyxy=[room,box],profiles=sections(h,c,r,main,room,box),
             placement_envelope=[min(positions),max(positions)],total_checks=len(positions),
             declared='No title or unit for the scale. Read palette order only. There is no output time or source coordinate to identify the physical focus. Plot axes run 20 to 200 by 20 for labels.',
             methods=['The p44 panel shows north toward the right. Coordinates are read on the native image, reference 273. The single section cannot supply the missing east-west coordinate.',
              'Fit only the upper part of the color field, holding the drawing out of the objective via chroma. Fit to x0,y0,w,h of the color rectangle. Hold out rows 602 through 799. Compare R-B and G-(R+B)/2. Half-height values use the row peak halfway to the median just inside the walls, in palette steps. These are not half-power widths.',
              'Global values include the whole displayed field. The three segment scores take maxima over the projected coffer footprint in three equal strips. The stress interval varies each edge of the coffer by two native pixels, using each fit and the mean of tied x positions per row.',
              'One drawing scale follows the wall spacing averaged at floor level. Even if the drawing is literal, the missing model grid spacing and a single view preclude a three-dimensional test. A point of maximum color need not be maximum acoustic flux. The floor position at burial is unknown.'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('slides',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    out=measure(args.slides)
    args.out.write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    print(out['source']['shape'],out['source']['digest_u8'])

