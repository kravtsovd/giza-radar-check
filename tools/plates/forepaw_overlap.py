"""Test plan overlap on a traced figure, without interpreting a velocity contour as a cavity.

Fig 28: Seyfzadeh and Schoch 2019, page 246. x,y are pixel centers of the
1846 x 1277 embedded raster. See the survey and direction programs for sources.
Neither figure supplies the third coordinate or a survey transformation.
"""
from pathlib import Path
import argparse
import json
import hashlib
import numpy as np
from forepaw_survey import parse, PAPER
from forepaw_direction import run, rounded

HERE=Path(__file__).resolve().parent
OUT=HERE/"forepaw_overlap.json"
# mark dashes, excluding apparent intersections with velocity curves where possible.
EDGES = {
    "north_outer": [[1224,266],[1285.5,266.1],[1340.2,265.3],[1381,265.6],[1427,266]],
    "north_inner": [[1366.8,382.7],[1426.7,378],[1482.7,374.7]],
    "south_inner": [[1398,447],[1430,445],[1488,445],[1548,447]],
    "south_outer": [[1297.8,576.4],[1344.7,573.8],[1386.6,571.5],[1430.1,569],[1468.5,566.6],[1506.4,564],[1545,562.1]],
}
LINES = {
    "north_outer":[[18488,18539]],
    "north_inner":[[19082,19089],[22793,22809]],
    "south_inner":[[19050,19070],[22810,22820]],
    "south_outer":[[18825,18884]],
}
# unlabelled boundaries in a twofold enlarged crop with top left (1270,130). No velocity calibration inferred.
# Columns = x, upper y, lower y. A label hides much of the eastern end. Keep those cells unclassified.
TRACES = {
    "inner":[[475,360,360],[480,340,383],[500,326,401],[515,316,414],[530,307,424],[545,304,432],[559,304,439]],
    "middle":[[370,352,352],[378,328,368],[400,301,388],[425,286,412],[451,274,429],[480,257,442],[500,256,453],[515,256,463],[545,261,476],[570,270,490],[605,283,502],[665,286,502],[710,286,502]],
    "wide":[[260,357,357],[265,338,381],[281,303,403],[300,283,425],[320,277,449],[345,267,466],[365,249,507],[376,243,531],[400,226,531],[425,215,528],[451,212,520],[480,214,516],[500,218,514],[515,222,514],[545,231,516],[560,235,520],[582,243,526],[603,247,531],[665,255,530],[710,255,529]],
}
ORIGIN = np.array([1641.5,706.])
SCALE = np.array([19.5,19.5])
TOE_X = 1596.


def rot(angle):
    a=np.radians(angle)
    return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])


def align(data, angle, tip, toe_px=TOE_X):
    # the forepaw end is schematic. Use two actual points on the southern toe as alternative ties.
    e0,n0,*_=data[20191]
    def relative(i):
        e,n,*_=data[i]
        return np.array([e0-e,n-n0]) @ rot(angle).T
    w0=(ORIGIN[0]-toe_px)/SCALE[0]-relative(tip)[0]
    marks={}
    for label,g in EDGES.items():
        xy=np.array([relative(j) for lo,hi in LINES[label] for j in range(lo,hi+1)])
        xy=xy[np.argsort(xy[:,0])]
        w,n=((ORIGIN-np.array(g))/SCALE).T
        sampled=np.interp(w-w0,xy[:,0],xy[:,1],left=np.nan,right=np.nan)
        marks[label]=(n-sampled)[np.isfinite(sampled)].tolist()
        if not marks[label]:
            raise ValueError('no tie to '+label)
    avg={k:float(np.median(v)) for k,v in marks.items()}
    n0=float(np.mean(list(avg.values())))
    err=[p-n0 for v in marks.values() for p in v]
    return dict(angle=angle,tip=tip,west=w0,north=n0,
                implied_north=marks,median_north=avg,rmse_m=float(np.sqrt(np.mean(np.square(err)))),
                edge_spread_m=float(np.ptp(list(avg.values()))))


def test(points, name):
    # Open at the raster edge, not a closed object. Beyond the trace the result is unknown.
    left,upper,lower=np.asarray(TRACES[name]).T
    west,north=np.moveaxis(points,-1,0)
    x,y=2*(ORIGIN[0]-1270-SCALE[0]*west)+.5,2*(ORIGIN[1]-130-SCALE[1]*north)+.5
    u=np.interp(x,left,upper)
    d=np.interp(x,left,lower)
    limits=(x<=left[-1])&(y>=0)&(y<1180)
    inside=(x>=left[0])&(y>=u)&(y<=d)&limits
    return inside,~limits


def counts(state):
    yes,unknown=state
    return [int(yes.sum()),int((~(yes|unknown)).sum()),int(unknown.sum())]


def point_grid(tie,bearings,fixed_n=None):
    n=tie['north'] if fixed_n is None else fixed_n
    return np.asarray([tie['west'],n])+bearings[:,2:4] @ np.diag([1.,-1.]) @ rot(tie['angle']).T


def assess(data):
    a,b=run()
    single=np.array([a["nominal"]])
    nominal=align(data,0.,19012)
    p=point_grid(nominal,single)
    collar=np.array([nominal["west"],nominal["north"]])
    path=collar+(p-collar)*np.arange(0,7.001,.01)[:,None]/5
    ties=[align(data,r,i) for r in [-2.,0.,2.] for i in [19012,18998]]
    all_tests=np.concatenate([point_grid(t,b) for t in ties])
    by_edge=np.concatenate([point_grid(t,b,e) for t in ties for e in t['median_north'].values()])
    controls=np.concatenate([point_grid(t,single) for t in ties])
    samples={}
    for key in TRACES:
        hit,unknown=test(path,key)
        ii=np.flatnonzero(hit)
        samples[key]={
            "nominal_at_5m":counts(test(p,key)),
            "nominal_hit_vertical_m":([float(ii[0]/100),float(ii[-1]/100)] if len(ii) else None),
            "nominal_unknown_steps_of_701":int(unknown.sum()),
            "six_plan_ties_at_5m":counts(test(controls,key)),
            "camera_by_ties_at_5m":counts(test(all_tests,key)),
            "camera_by_ties_by_individual_edges_at_5m":counts(test(by_edge,key)),
        }
    return {
        "source": PAPER, "pdf_sha256":"c80469a43a75506f600a7460f1d7cb82d42004ab929f96e2effe096c8f3b7217",
        "raster_sha256":"ea27030553470669dffc4c34bea4005af684c9c028ef15b0505dd07c61310802",
        "reading":"Dashes give a schematic surface reference. West and north axes follow Fig 28. East side open. No depth slice, cavity dimensions or drill result inferred.",
        "frame_28":{"origin_px":ORIGIN.tolist(),"pixels_per_m":SCALE.tolist(),"tip_x":TOE_X,
             "outline_xy":EDGES,"GDFS_tie_point_ranges":LINES, "trace_crop":[1270,130,1700,720],
             "trace_scale":2, "traces_x_ymin_ymax":TRACES},
        "fit":"Choose east origin from the southern toe. Each edge contributes its median implied north coordinate. Use their mean. No drill outcome enters.",
        "nominal_plan":nominal,"other_placements":ties,
        "drill_collar_WN_m":collar.tolist(),"at_five_metres_WN_m":p[0].tolist(),
        "camera_n":len(b), "plan_n":len(ties),"independent_DOF_note":"Views and contour choices share inputs. Counts are sensitivity diagnostics only.",
        "columns":["inside trace","outside trace","unreadable or past edge of trace"],
        "checks":samples,
        "photo_alternative":"If the bore starts just northwest of a rectangle extending only east and south as suggested in Fig 29, a due-south line could skirt its edge. The exact separation is unspecified.",
        "limitations":"It is unknown which contour, if any, represents an actual interface. No geographic points tie the seismic image to this survey. Corners, elevations and drill endpoints are not measured here."
    }


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('survey')
    p.add_argument('--check',action='store_true')
    options=p.parse_args()
    item=rounded(assess(parse(options.survey,'survey')))
    if options.check:
        if json.loads(OUT.read_bytes())!=item:
            raise ValueError("different numeric result")
    else:
        OUT.write_text(json.dumps(item,indent=2,allow_nan=False)+"\n")
    print(item['drill_collar_WN_m'],item['at_five_metres_WN_m'],item['nominal_plan']['median_north'])
    for name,v in item['checks'].items():
        print(name,*v.values())

