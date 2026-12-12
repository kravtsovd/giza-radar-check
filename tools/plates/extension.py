"""Calibrate the May 2025 broadcast against the Osiris archaeological section.
See extension_plan.json. The output is a drawing check, never a new depth observation.
"""
from pathlib import Path
import argparse
import hashlib
import json
import itertools
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
PLAN=HERE/'extension_plan.json'
R=json.loads(PLAN.read_bytes())

def read_image(file):
    im=Image.open(file).convert('RGB')
    assert list(im.size)==R['screen']
    image=np.asarray(im.crop(tuple(R['crop']))).astype(float)
    green=image[:,:,1]
    edges=[]
    for x,y1,y2 in R['circles_x_top_bottom']:
        dx,d=R['x_halfwidth'],R['search_each_side']
        pair=[]
        for y in (y1,y2):
            Y=np.arange(y-d,y+d+1)
            profile=green[Y,x-dx:x+dx+1].mean(1)
            w=np.maximum(0,np.percentile(profile,82)-profile)
            if w.max()<55:raise ValueError((x,y,'no clear rim'))
            w[w<0.35*w.max()]=0
            pair.append(float(w@Y/w.sum()))
        edges.append(pair)
    x1,y1,x2,y2=R['spot_box']
    prof=np.median(green[y1:y2,x1:x2],axis=1)
    dark=prof<55
    assert dark.sum()>=12
    black=np.nonzero(dark)[0]+y1
    out=dict(edges_y=edges,centers_y=np.mean(edges,1),target_y=np.mean(black),
             target_interval_y=[int(black.min()),int(black.max())],bottom_y=len(image)-1)
    return out

def vertices(y,z):
    # For nonnegative b it suffices that a+b*y_low <= z_high and a+b*y_high >= z_low.
    M=[[0,-1]]
    C=[0]
    for (l,r),(u,v) in zip(y,z):
        M.extend([[1,l],[-1,-r]])
        C.extend([v,-u])
    M,C=np.array(M,float),np.array(C,float)
    points=[]
    for i,j in itertools.combinations(range(len(M)),2):
        A=M[[i,j]]
        if abs(np.linalg.det(A))<1e-9:continue
        ab=np.linalg.solve(A,C[[i,j]])
        if np.all(M@ab<=C+1.e-8):points.append(ab)
    if not points:raise ValueError("Even the three upper boxes do not fit a ruler")
    return np.asarray(points)

def test(y,z,target,bottom):
    cloud=vertices(y,z)
    extrema=lambda a: [a.min(),a.max()]
    d0,d1=target
    mz=lambda r: cloud[:,0]+cloud[:,1]*r
    claim=R['claimed_m']
    high=cloud[np.argmax(mz(d1))]
    return dict(allowed_anchor_y=y,allowed_anchor_z=z,
                slope_m_px=extrema(cloud[:,1]),intercept_m=extrema(cloud[:,0]),
                target_m=[min(mz(d0)),max(mz(d1))],most_generous_line=high,
                lower_frame_m=extrema(mz(bottom)),earliest_row_for_claim=float(np.min((claim-cloud[:,0])/cloud[:,1])),
                fits_target=bool(min(mz(d0))<=claim<=max(mz(d1))),
                fits_by_bottom=bool(max(mz(bottom))>=claim))

def bounds(centers,edges,z,target,bottom):
    stress=z.copy()
    stress[-1]=R['alt_third_m']
    out={}
    for name,yy in [(str(i)+'px',np.c_[centers-i,centers+i]) for i in [0,5,15]]+[('whole_rim',edges)]:
        for suffix,zvalues in [('',z),('_high_roof',stress)]:
            out[name+suffix]=test(yy,zvalues,target,bottom)
    lo,hi=0.,300.
    for _ in range(40):
        mid=(lo+hi)/2
        yy=np.c_[centers-mid,centers+mid]
        if mid>0.499*(centers[-1]-centers[0]):
            hi=mid
            continue
        if test(yy,z,target,bottom)['fits_target']:hi=mid
        else:lo=mid
    return out,hi

def check(file):
    read=read_image(file)
    C=read['centers_y']
    z=np.asarray(R['y_landmark_m'])
    top=z.mean(1)
    yy=np.c_[np.ones_like(C),C]
    a,b=np.linalg.lstsq(yy,top,rcond=None)[0]
    dz=a+b*C-top
    p,last=read['target_y'],read['bottom_y']
    t=R['claimed_m']
    denom=(p-C[2])*b
    v_ratio=(t-top[2])/denom
    alt,minimum=bounds(C,np.array(read['edges_y']),z,R['spot_extremes_y'],last)
    ground_speeds={}
    for v in R['conditional_speeds_m_s']:
        ground_speeds[str(v)]=dict(two_way_time_s_for_200=2*t/v,
                             one_way_time_s_for_200=t/v,
                             required_speed_below_3_if_time_axis=v*v_ratio)
    return dict(source_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
           plan_sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest(),measured=read,
           fixed=dict(anchors_mid_m=top,intercept_m=a,slope_m_px=b,room_errors_m=dz,
                    target_m=a+b*p,bottom_m=a+b*last,pixel_to_reach_200=(t-a)/b,
                    speed_ratio_vs_upper_if_vertical_time_axis=v_ratio,
                    two_layer_hypothesis='Use the empirical upper slope and pin the break to the measured middle of room 3. Equal path multipliers, no obliquity correction.',
                    pair_m={str(i+1)+'-'+str(j+1):top[i]+(top[j]-top[i])*(p-C[i])/(C[j]-C[i]) for i,j in itertools.combinations(range(3),2)}),
           affine_sensitivity=alt,center_tolerance_to_allow_200_px=minimum,conditional_travel=ground_speeds,
           caution='No axis ticks or material profile are visible. This cannot recover the hidden algorithm, reject a nonlinear display, infer a depth or exclude a cavity.')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('image',type=Path)
    p.add_argument('--out',type=Path,default=HERE/'extension_results.json')
    x=p.parse_args()
    out=check(x.image)
    x.out.write_text(json.dumps(out,default=lambda a:a.tolist(),indent=2,allow_nan=False)+'\n')
    print(out['measured'],out['fixed'])
    print(out['center_tolerance_to_allow_200_px'])
    for key,r in out['affine_sensitivity'].items():
        print(key,r['target_m'],r['lower_frame_m'])
if __name__=='__main__':main()
