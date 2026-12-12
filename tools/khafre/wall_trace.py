"""Read Figures 96 and 97 by their axes and test two possible returns.

Public scans: https://www.ldolphin.org/egypt/egypt2/fig096.jpg and fig097.jpg
Run after wall.py. Measured arrow positions describe the scans, not the original traces.
"""
import argparse
import json
import itertools
from math import hypot
import numpy as np
from PIL import Image
from scipy.optimize import brentq
import wall

HERE=wall.HERE
S=wall.S
PLAN=HERE/"wall_trace_plan.json"
T=wall.read(PLAN)


def center(im,x,y0,y1,white=False):
    roi=im[y0:y1,x-3:x+4]
    if not white:
        roi=255-roi
    w=np.maximum(roi-72,0)
    xx=np.arange(x-3,x+4)
    tot=w.sum(1)
    assert np.sum(tot>0)>=2
    mask=tot>0
    return dict(centroid=np.sum(w*xx)/w.sum(),
        median_rows=np.median(np.sum(w[mask]*xx,axis=1)/tot[mask]),
        threshold=np.mean(np.broadcast_to(xx,roi.shape)[roi>113]))


def scale(x,dx):
    values=np.arange(len(x))*dx
    rate,offset=np.polyfit(values,x,1)
    fitted=values*rate+offset
    return dict(px_per_m=rate,zero_px=offset,
                max_residual_px=np.max(np.abs(fitted-x)),points=x)


def to_range(x,axis):
    return (x-axis["zero_px"])/axis["px_per_m"]


def width_test(im,spec,calc):
    # analysis Crop excludes most arrows. Track above/below the midline separately by threshold.
    y0,y1=spec["trace_range_y"]
    x0=int(spec["shaft_center_x"][-1])-20
    x1=min(im.shape[1]-20,int(spec["shaft_center_x"][-1])+40)
    result=[]
    for threshold in [120,165,200]:
        q=im[y0:y1,x0:x1]>threshold
        yy,xx=np.indices(q.shape)
        no_ink=~np.any(q,axis=0)
        top=np.min(np.where(q,yy,y1),axis=0)
        bottom=np.max(np.where(q,yy,0),axis=0)
        mid=spec["trace_center_y"]-y0
        size=np.maximum(bottom-mid,mid-top)
        size[no_ink]=0
        # Compare the two sides of the annotation, removing the arrow column itself.
        ranges=np.array([calc(k) for k in range(x0,x1)])
        r0=calc(spec["shaft_center_x"][-1])
        bins=[]
        for a,b in [(-4,-1),(1,4),(4,8)]:
            sel=(ranges-r0>=a)&(ranges-r0<b)
            if not np.any(sel):
                continue
            bins.append(dict(start_relative_m=a,end_relative_m=b,n=int(sel.sum()),
                             median_vertical_px=np.median(size[sel]),
                             maximum_vertical_px=int(np.max(size[sel])),
                             rms_px=np.sqrt(np.mean(size[sel]**2)),
                             blank=int(no_ink[sel].sum())))
        result.append(dict(threshold=threshold,bins=bins))
    return result


def digitize(root,face):
    spec=T["panels"][face]
    f=root/spec["file"]
    n=str(int(f.stem[-3:]))
    if wall.sha(f)!=T["sources"]["figure_sha256"][n]:
        raise ValueError(f"Wrong scan for {face}")
    with Image.open(f) as img:
        im=np.array(img.convert("L"),dtype=float)
    ty,by=spec["time_y"],spec["range_y"]
    tt=[center(im,x,*ty) for x in spec["ticks_time_ms"]]
    dd=[center(im,x,*by) for x in spec["ticks_range_m"]]
    tip=[center(im,x,*yi,True) for x,yi in zip(spec["shaft_center_x"],spec["shaft_y"])]
    w=(spec["trace_center_y"]-np.mean(ty))/(np.mean(by)-np.mean(ty))
    out={}
    for mode in ["centroid","median_rows","threshold"]:
        la=scale([x[mode] for x in tt],15)
        lb=scale([x[mode] for x in dd],10)
        def calc(x):
            return (1-w)*to_range(x,la)+w*to_range(x,lb)
        marks=[]
        for label,mark in zip(S["ranges_m"][face],tip):
            x=mark[mode]
            marks.append(dict(label=label,x=x,top_m=to_range(x,la),bottom_m=to_range(x,lb),
                arrow_m=calc(x),label_minus_arrow_m=label-calc(x),
                implied_corner_time_ms=calc(x)/1.5))
        out[mode]=dict(time_fit=la,range_fit=lb,fraction_height=w,marks=marks)
        if mode=="centroid":
            out["apparent_excursion_near_last_label"]=width_test(im,spec,calc)
    return out


def diagnostics(pts,rs):
    x,_,ys=wall.wall("south","symbol")
    def distances(x):
        return np.hypot(x-pts[:,0],ys-pts[:,1])
    raw=distances(x)
    base=raw-10
    r3,r4=rs[2],rs[4]
    d3,d4=raw[2:4]
    matches={}
    for k in (3,4):
        r=rs[2] if k==3 else rs[4]
        ax=raw[k-1]
        matches[str(k)]=dict(distance_m=ax,range_m=r,edge_prediction_m=base[k-1],
            signed_residual_m=ax-10-r,radius_needed_m=ax-r,
            speed_needed_m_s=3000*(ax-10)/r,
            plane_normal_angle_deg=np.degrees(np.arctan2(abs(x-pts[k-1,0]),ys-pts[k-1,1])),
            echo_m_if_r9_to_11=[ax-11,ax-9])
    def root(f):
        a,b=S["box"]["e"]
        if f(a)*f(b)>0:
            return None
        return brentq(f,a,b)
    x0=root(lambda u: np.diff(distances(u)[2:4])[0]-(r4-r3))
    x1=root(lambda u: (distances(u)[2]-10)/r3-(distances(u)[3]-10)/r4)
    return dict(x_symbol=x,single=matches,
        two_fitted_parameters_on_two_picks_no_degrees_of_freedom={
            "at_3000":None if x0 is None else dict(source_east_m=x0,radius_m=distances(x0)[2]-r3),
            "at_r10":None if x1 is None else dict(source_east_m=x1,speed_m_s=(distances(x1)[2]-10)*3000/r3)})


def symbols(pts):
    box=S["box"]
    a,b=box["e"]
    return [dict(y_screen=y,anchor_shift=shift,east_m=(e:=b-((y-118+shift)/202)*(b-a)),
                 third_m=hypot(e-pts[2,0],box["n"][0]-pts[2,1])-10,
                 fourth_m=hypot(e-pts[3,0],box["n"][0]-pts[3,1])-10)
            for y in T["symbology"]["south_candidates_y"] for shift in [-1,0,1]]


def controls(pts,ranges):
    # For two edges, two distinct left and two distinct right vertices suffice.
    # If every edge met a common endpoint, one side would have cardinality one.
    shifts,test,inside=wall.moves(pts)
    layouts=np.concatenate((pts[None],test),axis=0)
    x,_,ys=wall.wall("south","symbol")
    e=layouts[:,:,0]-x
    south=ys-layouts[:,:,1]
    angle=np.degrees(np.arctan2(abs(e),south))
    edges=np.hypot(south,e)-10
    err=abs(edges[:,:,None]-np.asarray(ranges))
    out={}
    for limit in [15,30,45,60,90]:
        delta=np.where(((angle<limit+1e-8)&(south>0)&(edges>=0))[:,:,None],err,np.inf)
        top={}
        for tol in [1,3,5]:
            hits=(delta<=tol)
            nleft=np.sum(np.any(hits,axis=2),axis=1)
            nright=np.sum(np.any(hits,axis=1),axis=1)
            meets=(nleft>=2)&(nright>=2)
            top[str(tol)]=dict(target_hits=[[int(i+1),int(j+1)] for i,j in zip(*np.where(hits[0]))],
                meets=bool(meets[0]),n_layouts_passing=int(meets[1:].sum()),n=len(test),
                n_clear_passing=int((meets[1:]&inside).sum()),n_clear=int(inside.sum()))
        out[str(limit)]=top
    return out


def jitter():
    plan=wall.read(wall.MARKS)["coordinates"]
    c=np.array(plan["image_corners_in_order"],float)
    st=np.array([[0,0],[1,0],[1,1],[0,1]],float)
    p=np.array(plan["numbered_pixels"],float)[2:4]
    sea=wall.points(1,S["side_m"])[2:4]
    x,_,ys=wall.wall("south","symbol")
    def bearing(corners,marks):
        u,v=st.T
        a,b=corners.T
        m=np.stack([np.c_[a,b,np.ones(4),np.zeros((4,3)),-u*a,-u*b],
                    np.c_[np.zeros((4,3)),a,b,np.ones(4),-v*a,-v*b]],axis=1)
        h=np.r_[np.linalg.solve(m.reshape(-1,8),st.ravel()),1].reshape(3,3)
        q=np.c_[marks,np.ones(len(marks))]@h.T
        uv=q[:,:2]/q[:,2:3]
        return (uv-.5)*[-S["side_m"],S["side_m"]]
    def span(v):
        return np.stack((np.min(v,axis=0),np.max(v,axis=0)),axis=1).tolist()
    shift=np.array(list(itertools.product([-2,2],repeat=2)))
    alt=np.concatenate([p+j for j in shift])
    base=bearing(c,p)
    assert np.max(abs(base-sea))<.001
    options=np.array([bearing(c+np.reshape(d,(4,2)),alt).reshape(-1,2,2)
                  for d in itertools.product([-2,2],repeat=8)]).reshape(-1,2,2)
    radii=np.linalg.norm(options-[x,ys],axis=-1)-10
    return dict(jitter="Move every coordinate of all four corners and each of the two mark centers by plus or minus two image pixels. One mark at a time in the reported marginal spans. This is a sensitivity sample, not a bound.",
        baseline_residual_m=float(abs(base-sea).max()),
        corner_configurations=256,combinations_per_mark=len(options),
        predicted_ranges_m=span(radii),
        maximum_position_shift_m=np.linalg.norm(options-sea,axis=-1).max(axis=0).tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--figures",required=True,type=wall.Path)
    root=p.parse_args().figures
    if wall.sha(PLAN)!=(HERE/"wall_trace_plan.sha256").read_text().split()[0] or wall.sha(HERE/"wall_results.json")!=T["input_sha256"]:
        raise ValueError("Plans or inputs changed")
    panels={face:digitize(root,face) for face in wall.FACES}
    drawn=[item["arrow_m"] for item in panels["south"]["centroid"]["marks"]]
    pts=wall.points(1,S["side_m"])
    modes={}
    for source,rr in [("label",S["ranges_m"]["south"]),("arrow",drawn)]:
        modes[source]=dict(target=diagnostics(pts,rr),controls=controls(pts,rr),
                            mirrored_controls=controls(wall.points(-1,S["side_m"]),rr))
    result=dict(panels=panels,positions=symbols(pts),choices=modes,pixel_test=jitter(),
                plan_sha256=wall.sha(PLAN),limits=T["uncertainties"])
    out=HERE/"wall_trace_results.json"
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(wall.sha(out))
    for name,g in panels.items():
        print(name,[round(x["arrow_m"],3) for x in g["centroid"]["marks"]])
    for name,m in modes.items():
        print(name,[(k,x["meets"],x["n_clear_passing"],x["n_clear"]) for k,x in m["controls"]["90"].items()])


if __name__=="__main__":
    main()
