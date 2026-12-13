"""Recover the apparent drill direction with two views of the same shaft line.

The rig, pyramid tops and surveyed base coordinates are the inputs. Field labels
and the seismic drawing do not enter the camera fit. This is a sensitivity check
on hand-picked marks in a compressed video, not a downhole direction survey.
"""
from pathlib import Path
import argparse
import json
import hashlib
from itertools import product
import numpy as np
from scipy.optimize import brentq, root

HERE = Path(__file__).resolve().parent
SURVEY = HERE / "forepaw_survey.json"
OUT = HERE / "forepaw_direction.json"
CHECKSUM = "6e14d473a77daf73b2072200a9d2ca8e9a10d2f363141fae9a0a64fc1ef29278"
SOURCE = "https://www.youtube.com/watch?v=3qGzfZHWbZE"
# image coordinates (right, down) in a 1280 x 720 frame at the named second.
SHOTS = {
    "63": {"khafre": [257,99], "khufu": [948,45], "axis": [[449,612],[661,355]], "camera_ENU_m": [2,-1,1]},
    "170": {"khafre": [902,86], "axis": [[529,563],[635,458]], "camera_ENU_m": [4,2,1]},
    "98": {"khafre": [1244,-4], "axis": [[593,532],[736,391]], "camera_ENU_m": [3,3,1]},
}
CENTER = np.array([640.,360.])


def unit(v):
    return np.asarray(v) / np.linalg.norm(v)


def pixel(xy, f, c=CENTER):
    return unit([*(np.asarray(xy)-c), f])


def basis(a, b):
    u = unit(a)
    w = unit(np.cross(a, b))
    return np.stack((u, np.cross(w, u), w), axis=1)


def orient(azimuth, pitch, roll):
    # columns take right, down, forward to east, north, up. Azimuth is clockwise from north.
    a,b,c = np.radians([azimuth, pitch, roll])
    r = np.array([np.cos(a), -np.sin(a), 0.])
    d = np.array([np.sin(a)*np.sin(b), np.cos(a)*np.sin(b), -np.cos(b)])
    front = np.array([np.sin(a)*np.cos(b), np.cos(a)*np.cos(b), np.sin(b)])
    return np.stack((r*np.cos(c)+d*np.sin(c), -r*np.sin(c)+d*np.cos(c), front),axis=1)


def two_summits(marks, world, center):
    # match the angular separation, then align the two ray frames. Neither drill line enters the calibration.
    cosine = unit(world[0]) @ unit(world[1])
    def residual(f):
        return pixel(marks[0],f,center) @ pixel(marks[1],f,center) - cosine
    f = brentq(residual,300.,3000.)
    rays = [pixel(m,f,center) for m in marks]
    rot = basis(*world) @ basis(*rays).T
    assert max(np.linalg.norm(rot @ p-unit(t)) for p,t in zip(rays,world)) < 1.e-8
    return f, rot


def one_summit(mark, world, f, center, roll):
    r = pixel(mark, f, center)
    t = unit(world)
    def residual(yp):
        return (orient(*yp,roll) @ r-t)[[1,2]]
    sol = root(residual,[259.,0.])
    rot = orient(*sol.x,roll)
    assert np.linalg.norm(rot @ r - t) < 1.e-7
    return rot


def normal(endpoints, f, R, center, tilt=0.):
    # a line in the image is a plane of possible spatial directions. It does not locate either end in space.
    xy = np.asarray(endpoints, float)
    t = np.radians(tilt)
    a = np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    xy = xy.mean(0) + (xy-xy.mean(0)) @ a.T
    return unit(R @ np.cross(*(pixel(x, f, center) for x in xy)))


def bearing(n1, n2):
    d = unit(np.cross(n1,n2))
    if d[2] > 0:
        d = -d
    # Positive angle goes west of due south. Positive west increases the plan's horizontal coordinate.
    west = np.degrees(np.arctan2(-d[0], -d[1]))
    dip = np.degrees(np.arcsin(-d[2]))
    return np.array([west, dip, -5*d[0]/abs(d[2]), -5*d[1]/abs(d[2])]), d


def first(K,U,shift=0,dh=0,ex=0,ey=0,dx=0,dy=0):
    s = SHOTS["63"]
    c = CENTER+[dx,dy]
    p = np.array(s["camera_ENU_m"])+[ex,ey,0]
    world = [K-p+[0,0,dh], U-p-[0,0,dh]]
    marks = [np.array(s["khafre"])+[0,shift],np.array(s["khufu"])-[0,shift]]
    return two_summits(marks,world,c)


def later(K,f,tag="170",roll=0,dx=0,dy=0,shift=0):
    s = SHOTS[tag]
    return one_summit(np.array(s["khafre"])+[0,shift],K-s["camera_ENU_m"],f,CENTER+[dx,dy],roll)


def run():
    if hashlib.sha256(SURVEY.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("check survey data")
    anchors = json.loads(SURVEY.read_bytes())["base_centers_ENU_m_from_candidate"]
    K = np.array(anchors["Khafre"])+[0,0,136.4]
    U = np.array(anchors["Khufu"])+[0,0,138.5]
    f,R = first(K,U)
    n = normal(SHOTS["63"]["axis"],f,R,CENTER)
    m = normal(SHOTS["170"]["axis"],f,later(K,f),CENTER)
    main, vec = bearing(n,m)
    assert abs(n @ vec)+abs(m @ vec)<1.e-9
    # A different view, already seen during interpretation. Only a rough check as the Khafre summit clips the frame.
    check = normal(SHOTS["98"]["axis"],f,later(K,f,tag="98"),CENTER)
    check_result,_ = bearing(n,check)
    camera_rows = []
    rows = []
    # finite stress set. Each row is a geometry choice, not a new observation. No probability weights.
    for roll,focal in product([-3.,0.,3.],[750.,f,1100.,1350.]):
        m2 = normal(SHOTS["170"]["axis"],focal,later(K,focal,roll=roll),CENTER)
        camera_rows.append(dict(roll=roll,f=focal,est=bearing(n,m2)[0].tolist()))
        for i,j in product([-1.5,0.,1.5],repeat=2):
            n2 = normal(SHOTS["63"]["axis"],f,R,CENTER,i)
            m2 = normal(SHOTS["170"]["axis"],focal,later(K,focal,roll=roll),CENTER,j)
            rows.append(bearing(n2,m2)[0])
    separate = []
    for shift,dh,ex,ey,dx,dy in product([-5.,5.],[-4.,4.],[-3.,3.],[-3.,3.],[-16.,16.],[-10.,10.]):
        fa,Ra = first(K,U,shift,dh,ex,ey,dx,dy)
        ca = CENTER+[dx,dy]
        a1 = normal(SHOTS["63"]["axis"],fa,Ra,ca)
        a2 = normal(SHOTS["170"]["axis"],fa,later(K+[0,0,dh],fa,dx=dx,dy=dy,shift=shift),ca)
        separate.append(bearing(a1,a2)[0])
    return {
        "source":SOURCE, "width_height":[1280,720], "marks":SHOTS, "survey":CHECKSUM,
        "coordinate_note":"Camera positions are approximate viewing points in metres relative to the survey mark. The clipped summit in shot 98 is extrapolated.",
        "nominal_height_above_base_m":{"Khafre":136.4,"Khufu":138.5},
        "height_reference":"https://cairofirsthand.vercel.app/giza/pyramid-dimensions/",
        "assumptions":"Pinhole camera with square pixels, image center as principal point. Same focal length and level roll in the second view for the central estimate. Straight bore, same setup. No optical or deviation survey.",
        "estimated_first_focal_px":float(f), "direction_ENU":vec.tolist(),
        "plane_angle_deg":float(np.degrees(np.arccos(abs(n @ m)))),
        "columns":["degrees west of south", "dip below horizontal in degrees", "metres west at 5 m vertical", "metres south at 5 m vertical"],
        "nominal":main.tolist(), "camera_only":camera_rows,
        "other_view_63_98":check_result.tolist(),
        "misfit_98_plane_degrees":float(np.degrees(np.arcsin(abs(check @ vec)))),
        "tilt_choices_degrees":[-1.5,0,1.5],
        "camera_plus_tilts_n":len(rows), "camera_plus_tilts_min_max":[np.min(rows,0).tolist(),np.max(rows,0).tolist()],
        "other_stress":"Opposed summit marks +/-5 px vertically and opposed heights +/-4 m. First camera +/-3 m east and north. Common principal point +/-16 horizontal and +/-10 vertical pixels. Second roll 0 with same focal.",
        "other_stress_n":len(separate), "other_stress_min_max":[np.min(separate,0).tolist(),np.max(separate,0).tolist()],
        "interpretation":"Separate ranges show which assumptions matter. They do not bound every possible lens, camera placement or trajectory."
    }, np.asarray(rows)


def rounded(x):
    return json.loads(json.dumps(x),parse_float=lambda t: round(float(t),6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = rounded(run()[0])
    if args.check:
        if json.loads(OUT.read_bytes()) != data:
            raise ValueError("reading differs")
    else:
        OUT.write_text(json.dumps(data,indent=2, allow_nan=False)+"\n")
    print(data["nominal"],data["other_view_63_98"],data["misfit_98_plane_degrees"])
    print(data["camera_plus_tilts_min_max"],data["other_stress_min_max"])

