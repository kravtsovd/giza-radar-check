"""Can one ceiling explain the chamber, passage and wall observations?

The survey sources, interpretation and limitations belong to common_plan.json.
Only geometric statements are made. A late return can have a longer path.
"""
from math import hypot, sqrt
import json
import wall

HERE=wall.HERE
FILE=HERE/"common_plan.json"
Q=wall.read(FILE)
SET=Q["sweep"]
S=wall.S
F=SET["reference"]


def stations():
    a,b=wall.BOX["e"]
    c,d=wall.BOX["n"]
    m=S["wall_marks"]
    corners=m["chamber_nw_ne_se_sw_px"]
    x0,y0=corners[1]
    x1,y1=corners[3]
    def convert(x,y):
        return b-(b-a)*(y-y0)/(y1-y0), d-(d-c)*(x-x0)/(x1-x0)
    return [{k:convert(*xy) for k,xy in m[key].items()} for key in
            ["clear_interior_labels_tx_rx_midpoint_px","passage_labels_tx_rx_midpoint_px"]]


def nearest(group,pts,r):
    out={}
    for k,(e,n) in group.items():
        v,m=min((hypot(e-x,n-y),j) for j,(x,y) in enumerate(pts,1))
        out[k]=dict(distance_to_axis_m=v,mark=m,u=max(0,v-r))
    return out


def fit_floor(us,scale):
    # analysis Minimax fit balances errors at the smallest and largest offsets.
    a,b=min(us),max(us)
    t=F*scale
    lower=t-(b*b-a*a)/(4*t)
    h=sqrt(max(0,lower**2-a*a)) if lower>a else 0.
    worst=max(abs(hypot(v,h)/scale-F) for v in (a,b))
    return h,worst


def interval(us,values,err,scale):
    result=[0.,float("inf")]
    for u,t in zip(us,values):
        a=max(0,t-err)*scale
        b=(t+err)*scale
        if b<u:
            return None
        result=[max(result[0],sqrt(max(0,a*a-u*u))),
                min(result[1],sqrt(max(0,b*b-u*u)))]
        if result[1]<result[0]:
            return None
    return result


def intersection(floor,wall_us,wall_labels,err,scale,sensor):
    fa=interval(floor,[F]*len(floor),err,scale)
    wa=interval(wall_us,wall_labels,err,scale)
    if not fa or not wa:
        return None
    lo=max(fa[0],wa[0]-sensor[1])
    hi=min(fa[1],wa[1]-sensor[0])
    if hi<lo:
        return None
    h=(hi+lo)/2
    z=max(wa[0],h+sensor[0])
    return h,z-h


def joint(us,ws,labels,scale,limits):
    lo,hi=0.,160.
    for _ in range(58):
        mid=(lo+hi)/2
        if intersection(us,ws,labels,mid,scale,limits):
            hi=mid
        else:
            lo=mid
    h,z=intersection(us,ws,labels,hi,scale,limits)
    disk=[hypot(v,h)/scale for v in us]
    walls=[hypot(v,h+z)/scale for v in ws]
    err=max([abs(q-F) for q in disk]+[abs(a-b) for a,b in zip(walls,labels)])
    assert abs(hi-err)<1.e-7
    return dict(worst=err,drop=h,sensor=z,wall_prediction_m=walls,
                floor_range=[min(disk),max(disk)])


def forecast(h,ws,labels,scale,sensor):
    def diffs(height):
        return [hypot(w,h+height)/scale-label for w,label in zip(ws,labels)]
    # Monotone wall residuals. The minimax point is a boundary or the zero of the extreme sum.
    lo,hi=sensor
    for _ in range(54):
        mid=(lo+hi)/2
        drift=diffs(mid)
        if max(drift)+min(drift)>0:
            hi=mid
        else:
            lo=mid
    z=(lo+hi)/2
    return dict(sensor=z,predicted=[v+b for v,b in zip(diffs(z),labels)],
                worst=max(abs(v) for v in diffs(z)))


def study(pts,r,speed,arrows=None,detail=False):
    a,b=stations()
    ratios=speed/3000
    f=nearest(a,pts,r)
    t=nearest(b,pts,r)
    us=[row["u"] for row in f.values()]
    h,e=fit_floor(us,ratios)
    room=[hypot(v,h)/ratios for v in us]
    out=dict(radius=r,speed_m_s=speed,drop_from_floor=h,
        depth_below_base_m=h-wall.BOX["floor_z"],worst_floor_m=e,marks=sorted(set(row["mark"] for row in f.values())),
        floor_range=[min(room),max(room)],tunnel={})
    for k,item in t.items():
        dh=sqrt(max(0,(ratios*max(room))**2-item["u"]**2))-h
        preds=[hypot(item["u"],h+z)/ratios for z in SET["tunnel_lift_m"]]
        out["tunnel"][k]=dict(mark=item["mark"],apparent_m=preds,
            required_lift_to_exceed_room_max_m=dh,range_margin=[q-max(room) for q in preds])
    if detail:
        out["floor_points"]=f
        out["passage_points"]=t
        out["windows"]={str(width):interval(us,[F]*len(us),width,ratios) for width in SET["floor_band_m"]}
        for i,(k,row) in enumerate(f.items()):
            h_1,err_1=fit_floor(us[:i]+us[i+1:],ratios)
            row.update(fit_m=room[i],omitted_drop=h_1,others_worst=err_1,
                       predicted_omitting_this_point=hypot(us[i],h_1)/ratios)
    if arrows is not None:
        x,_,y=wall.wall("south","symbol")
        ws=[max(0,hypot(xx-x,yy-y)-r) for xx,yy in pts[2:4]]
        out["south"]={}
        for kind,labels in [("labels",[37.5,67]),("drawn",arrows)]:
            out["south"][kind]={}
            for key,limits in [("bounded",SET["wall_source_height_m"]),("fixed",[1.,1.])]:
                out["south"][kind][key]=dict(heldout=forecast(h,ws,labels,ratios,limits),
                                       joint=joint(us,ws,labels,ratios,limits))
    return out


def main():
    if wall.sha(FILE)!=(HERE/"common_plan.sha256").read_text().split()[0]:
        raise ValueError("Wrong plan")
    if wall.sha(wall.MARKS)!=Q["sources"]["marks_file_sha256"]:
        raise ValueError("Wrong plan marks")
    marks=wall.read(HERE/"wall_trace_results.json")["panels"]["south"]["centroid"]["marks"]
    arrows=[marks[k]["arrow_m"] for k in [2,4]]
    result={"plan_sha256":wall.sha(FILE),"south_drawn":arrows,
            "source_positions_en":stations(),"passage_lifts_m":SET["tunnel_lift_m"],
            "plane_reference":{"at_nominal_speed_m":F,"worst":0,"tunnel_at_equal_level_m":F},
            "units":"Apparent one-way metres on the report scale. Drop and source height in geometric metres.",
            "limits":Q["limits"]}
    for sign in SET["orientation"]:
        pts=wall.points(sign,S["side_m"])
        key="signed" if sign==1 else "mirror"
        opts=arrows if sign==1 else None
        base=study(pts,10,3000,opts,True)
        grid=[study(pts,r,v,opts) for r in SET["radius_m"] for v in SET["speed_m_s"]]
        result[key]=dict(primary=base,sensitivity=grid)
        print(key,base["marks"],base["drop_from_floor"],base["worst_floor_m"],
              base["tunnel"]["12"]["required_lift_to_exceed_room_max_m"])
        if opts:
            print(base["south"]["labels"])
    dest=HERE/"common_results.json"
    dest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(wall.sha(dest))


if __name__=="__main__":
    main()
