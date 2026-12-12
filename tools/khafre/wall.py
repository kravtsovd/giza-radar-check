"""Direct and delayed returns from a cylinder under a square-base drawing.

Source figures and assumptions are specified by wall_plan.json. Distances are in m.
Sources are colocated with receivers for the geometric check. A plane reflection
from a round wall returns to that position only along a local surface normal.
"""
import json
import hashlib
from pathlib import Path
from math import sqrt, hypot, inf, atan2, degrees, floor, ceil
import numpy as np

HERE=Path(__file__).resolve().parent
PLAN=HERE/"wall_plan.json"
MARKS=HERE/"protocol.json"
read=lambda path: json.loads(path.read_text())
sha=lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
S=read(PLAN)
BOX=S["box"]
P=S["primary_mode_m_s"]
Q=S["shear_m_s"]
MODES={"PP":P,"SS":Q,"PS":2/(1/P+1/Q)}
FACES={"north":1,"south":-1}


def points(sign,side):
    uv=read(MARKS)["coordinates"]["unit_square_uv"]
    return np.array([[side*(.5-u),side*sign*(v-.5)] for u,v in uv])


def wall(face,kind):
    lo,hi=BOX["e"]
    n=BOX["n"][int(face=="north")]
    if kind=="symbol":
        data=S["wall_marks"]
        t,b=[data["chamber_nw_ne_se_sw_px"][i][1] for i in (1,3)]
        y=data["wall_symbols_xy_for_sensitivity_only"][face][1]
        lo=hi=hi-(y-t)*(hi-lo)/(b-t)
    return lo,hi,n


def ray(pt,face,kind):
    a,b,n=wall(face,kind)
    e,y=pt
    dx=max(a-e,e-b,0.)
    outward=FACES[face]*(y-n)
    far=max(abs(a-e),abs(b-e))
    return dx, far, outward


def gap(span,r):
    return max(span[0]-r,r-span[1],0.)


def direct(pt,face,kind,radius):
    near,far,dn=ray(pt,face,kind)
    if dn<=0:
        return None
    dlo,dhi=hypot(near,dn),hypot(far,dn)
    if dhi<=radius:
        return None
    spec=[max(0,dlo-radius),dhi-radius]
    normal=None
    if near<=radius:
        # analysis Crossing the rim on a normal-to-wall ray differs from backscatter.
        normal=[max(0,dn-sqrt(max(0,radius**2-near**2))),
                dn-sqrt(max(0,radius**2-min(far,radius)**2))]
    return dict(range_spec=spec, distance_to_axis=[dlo,dhi],
                incidence_angle_deg=[degrees(atan2(u,dn)) for u in [near,far]],
                entry_beam_normal=normal,
                farthest_visible_surface_along_tangent=sqrt(max(0,dhi*dhi-radius*radius)),
                source_enclosed_at_nearest_position=dlo<=radius)


def one_target(pts,face,r,kind,j):
    pt=pts[j-1]
    near,far,dn=ray(pt,face,kind)
    data=direct(pt,face,kind,10)
    spec=data["range_spec"]
    def diagnostic(rad):
        q=direct(pt,face,kind,rad)
        if q is None:
            return None
        h=q["range_spec"]
        return dict(radius=rad,specular=h,gap=gap(h,r),
            gap_allow_ten_percent=max(0,gap(h,r)-r*.1))
    data.update(mark=j, observed_m=r,
        axis_miss_normal_endpoint=hypot(near,dn-r),
        lateral_interval=[near,far],observed_two_way_ms=r*2000/P,
        signed_radius_needed=[v-r for v in data["distance_to_axis"]],
        implied_speed_m_s=[P*v/r for v in spec],
        edge_drop_below_source_if_reachable_m=[sqrt(r*r-v*v) if v<=r else None for v in reversed(spec)],
        observed_minus_specular_m=[r-v for v in reversed(spec)],
        beam_normal_miss=gap(data["entry_beam_normal"],r) if data["entry_beam_normal"] else None,
        modes={mode:dict(speed_m_s=v,one_way_equivalent=v*r/P,
           residual_m=gap(spec,v*r/P),predicted_ms=[2000*d/v for d in spec]) for mode,v in MODES.items()},
        radius_grid=[diagnostic(rad) for rad in S["radii_m"]])
    return data


def scan(pts,kind):
    out={}
    for face in FACES:
        candidates={str(j):direct(pt,face,kind,10) for j,pt in enumerate(pts,1)}
        candidates={k:v for k,v in candidates.items() if v}
        predicted={}
        for r in S["ranges_m"][face]:
            def distance_to_normal(pt):
                near,_,dn=ray(pt,face,kind)
                return hypot(near,dn-r)
            normal=min((distance_to_normal(pt),j) for j,pt in enumerate(pts,1))
            incident=min([(gap(q["entry_beam_normal"],r),k) for k,q in candidates.items()
                       if q["entry_beam_normal"]],default=None)
            modes={}
            for mode,v in MODES.items():
                rr=v*r/P
                best=min((gap(q["range_spec"],rr),k) for k,q in candidates.items())
                modes[mode]=dict(closest_mark=int(best[1]),miss_m=best[0],
                    hits_within_10_percent=[int(k) for k,q in candidates.items()
                               if gap(q["range_spec"],rr)<=.1*rr])
            predicted[str(r)]=dict(normal_to_axis_miss_mark=normal,
                    normal_to_rim_miss_mark=incident,nearest_specular_match=modes)
        out[face]=dict(source_span_ee_n=wall(face,kind),forward_marks=candidates,
                       returns=predicted)
    return out


def clearance(pts):
    dx=np.maximum(np.maximum(BOX["e"][0]-pts[...,0],pts[...,0]-BOX["e"][1]),0)
    dy=np.maximum(np.maximum(BOX["n"][0]-pts[...,1],pts[...,1]-BOX["n"][1]),0)
    return np.hypot(dx,dy).min(axis=-1)-10


def moves(pts):
    edge=S["side_m"]/2-10
    grid=[np.arange(ceil(-edge-a.min()),floor(edge-a.max())+1)
          for a in pts.T]
    shifts=np.array(np.meshgrid(*grid)).reshape(2,-1).T
    shifts=shifts[(shifts!=0).any(axis=1)]
    tests=pts+shifts[:,None,:]
    inside=clearance(tests)>=0
    return shifts,tests,inside


def competitors(pts,kind,group):
    shifts,tests,inside=moves(pts)
    allsets=np.concatenate((pts[None],tests))
    es=allsets[...,0]
    gaps=[]
    for face,sign in FACES.items():
        a,b,n=wall(face,kind)
        dn=sign*(allsets[...,1]-n)
        dl=np.hypot(np.maximum(np.maximum(a-es,es-b),0),dn)-10
        dh=np.hypot(np.maximum(np.abs(es-a),np.abs(es-b)),dn)-10
        for r in S[group][face]:
            gg=np.maximum(np.maximum(dl-r,r-dh),0)
            gaps.append(np.where((dn>0)&(dh>=0),gg,np.inf))
    diff=np.stack(gaps,axis=1)
    closest=diff.min(axis=(1,2))
    def comp(values,smaller=False):
        actual=values[0]
        comparison=values[1:]
        good=(comparison<=actual+1e-8) if smaller else (comparison>=actual)
        def subset(indices):
            hits=int(np.sum(good&indices))
            n=int(indices.sum())
            return dict(at_least_as_close=hits,alternatives=n,share=hits/n if n else None)
        return dict(original=actual.item(),no_chamber_overlap=subset(inside),
                    allow_chamber_overlap=subset(np.ones_like(inside)))
    rr={"minimum_miss_m":comp(closest,True)}
    for tol in [1,3,5]:
        rr[str(tol)]=dict(n_distinct_echoes=comp((diff.min(axis=2)<=tol).sum(axis=1)),
                           n_distinct_marks=comp((diff.min(axis=1)<=tol).sum(axis=1)))
    return rr


def main():
    if sha(MARKS)!=S["source"]["marks_file_sha256"] or sha(PLAN)!=(HERE/"wall_plan.sha256").read_text().split()[0]:
        raise ValueError("Check the drawing or the fixed plan")
    result={"plan_sha256":sha(PLAN),"datum":"SRI apparent ranges, PP scale 3000 m/s",
            "limits":S["scope"],"orientations":{}}
    for sign,k,face,r in [(1,"signed","north",63),(-1,"mirror","south",67)]:
        pts=points(sign,S["side_m"])
        alt=points(sign,S["alternate_side_m"])
        out={"points":pts.tolist(),"minimum_clearance_chamber_plan_m":clearance(pts)}
        for kind in ["wall","symbol"]:
            out[kind]=dict(layout=scan(pts,kind),primary=one_target(pts,face,r,kind,7),
                   alternate_base=one_target(alt,face,r,kind,7),
                   controls={group:competitors(pts,kind,group)
                             for group in ["ranges_m","direct_candidate_ranges_m"]})
        result["orientations"][k]=out
    path=HERE/"wall_results.json"
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(sha(path))
    for ori,out in result["orientations"].items():
        for kind in ["wall","symbol"]:
            w=out[kind]
            b=w["primary"]
            print(ori,kind,"specular",b["range_spec"],"speed",b["implied_speed_m_s"],"drop",b["edge_drop_below_source_if_reachable_m"])
            print({k:(a["minimum_miss_m"]["original"],a["minimum_miss_m"]["no_chamber_overlap"]["share"]) for k,a in w["controls"].items()})


if __name__=="__main__":
    main()
