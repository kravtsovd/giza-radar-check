"""Check the internal scale of the Italian images, not the site.
https://github.com/kravtsovd/giza-radar-check/issues/10#issuecomment-7689829172
Requires the original gallery image. OpenCV uses BGR channels.
"""
from pathlib import Path
import cv2
import hashlib
import numpy as np
import argparse,json,math
from itertools import product
RECORD='https://github.com/kravtsovd/giza-radar-check/issues/10#issuecomment-7689829172'
SOURCE='https://archaeologicalrescue.org/wp-content/uploads/2026/06/42.jpg'
FILE='2bf3692dc2a120c85b1cb28fcf1ce8579472c4e1c8167b7a12403381a5789bb9'
L,W,H,TARGET,AREA=73.,25.8,25.9,24500.,1420.
BOXES=[(2390,265,3240,607),(2390,1110,3240,1316)]
THRESHOLDS=((30,10),(20,5),(50,15))
EXPAND=(0,3,6,12)

def solid(img,box,t):
    u,v,x,y=box
    b,g,r=img[v:y,u:x].astype(int).transpose(2,0,1)
    mask=((r>=t[0])&(r-b>=t[1])).astype('uint8')
    n,lab,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    k=1+np.argmax(stats[1:,4])
    l,top,w,h,area=map(int,stats[k])
    side=lab[top:top+h,l:l+w]==k
    assert side.any(0).all() and side.any(1).all()
    return side,dict(threshold=t,rect=box,detected_xywh=[l+u,top+v,w,h],pixels=area,
            bbox_fill=area/(w*h),other=int(mask.sum())-area,margins=[l,top,x-u-l-w,y-v-top-h])

def extent(m,delta):
    h,w=m.shape
    expanded=cv2.dilate(m.astype('uint8'),np.ones((2*delta+1,2*delta+1),'uint8'),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    lower=expanded.argmax(axis=0)
    higher=h-expanded[::-1].argmax(axis=0)
    return (higher-lower).astype('int64')

def bounds(a,b,Hpix,Wpix):
    # each column is half-open. Refine both grids to a common integer partition of [0,1]. No quadrature or rounding to nearest column.
    n=math.lcm(len(a),len(b))
    h=np.repeat(a,n//len(a))
    w=np.repeat(b,n//len(b))
    joint=int(np.dot(h,w))
    reverse=int(np.dot(h,w[::-1]))
    high=int(np.dot(np.sort(h),np.sort(w)))
    assert max(joint,reverse)<=high<=min(int(h.sum())*Wpix,int(w.sum())*Hpix)
    factor=L*H*W/(n*Hpix*Wpix)
    # For a separate conditional test, suppose the entire silhouette projects vertically onto no more than the stated base area.
    def clamp(h,w):
        order=np.argsort(-h)
        accum=np.cumsum(w[order])
        max_counts=AREA*n*Wpix/(L*W)
        use=np.diff(np.r_[0.,np.minimum(accum,max_counts)])
        return float(np.sum(h[order]*use)*factor)
    cap=clamp(h,w)
    assert cap<=joint*factor+1e-6
    return dict(n=n,side_fraction=float(a.mean()/Hpix),top_fraction=float(b.mean()/Wpix),
         top_area_m2=float(L*W*b.mean()/Wpix),side_area_m2=float(L*H*a.mean()/Hpix),
         side_only_m3=L*W*H*float(a.mean()/Hpix),top_only_m3=L*W*H*float(b.mean()/Wpix),
         aligned_m3=joint*factor,reversed_m3=reverse*factor,permuted_m3=high*factor,
         required_fraction=TARGET/(joint*factor),if_base_is_projection_m3=cap,
         exact=[joint,reverse,high,n*Hpix*Wpix])

def diagram():
    # Manual estimates in section 6 on a 1240 by 462 crop from (2060,1330).
    # Total base and head bottom are the other segment's end. Extremal shifts below preserve shared ends.
    y=[107,181,332]
    x=[59,67,596,630]
    e=4
    def values(a):
        ys=a[:3];xx=a[3:]
        ratio=(ys[1]-ys[0])/(ys[2]-ys[0])
        along=(xx[2]-xx[1])/(xx[3]-xx[0])
        return [ratio,along]
    pairs=[values(np.array(xy)+q)for xy in [y+x]for q in product([-e,e],repeat=7)]
    head,body=[list(map(float,ends))for ends in np.array([np.min(pairs,0),np.max(pairs,0)]).T]
    claim_head=[.375,.385]
    claim_body=[2.845*(1-.385)/2.825,2.855*(1-.375)/2.815]
    return dict(origin=[2060,1330],top_join_base=y,total_left_body_left_body_right_total_right=x,
        plus_minus=e,drawn_point=values(y+x),drawn_head_fraction=head,drawn_body_length_fraction=body,
        table_head_fraction=claim_head,table_body_length_fraction=claim_body,
        body_formula='(body length / body height) (1 - head / total height) / (total length / total height)',
        gaps=[claim_head[0]-head[1],body[0]-claim_body[1]],head_height_m=.38*H,
        body_length_m=2.85*(1-.38)*H)

def compute(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==FILE
    image=cv2.imread(str(path))
    assert image.shape==(2479,3308,3)
    rows=[]
    for threshold in THRESHOLDS:
        (left,p),(top,q)=[solid(image,box,threshold)for box in BOXES]
        results=[]
        for delta in EXPAND:
            a=extent(left,delta);b=extent(top,delta)
            results.append(dict(delta=delta,**bounds(a,b,len(left),len(top))))
        rows.append(dict(side=p,top=q,bounds=results,side_profile=extent(left,0).tolist(),top_profile=extent(top,0).tolist()))
    return dict(plan=RECORD,gallery=SOURCE,digest=FILE,dims=[L,W,H],volume_m3=TARGET,base_m2=AREA,
        volume_box_fraction=TARGET/(L*W*H),base_box_fraction=AREA/(L*W),
        mean_height_m_if_prism=TARGET/AREA,diagram=diagram(),measurements=rows,
        limits='Conditional geometric ceilings. The 3D object must fit both silhouettes as scaled parallel projections. Dilation inside fixed extrema. The area cap excludes overhangs. A permissive ceiling does not prove a body fills that volume.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    r=compute(a.image)
    print(r['diagram'])
    for row in r['measurements']:
        print(row['side'],row['top'])
        for d in row['bounds']:
            print(d['delta'],*[round(d[k],3)for k in ('side_only_m3','top_only_m3','top_area_m2','aligned_m3','reversed_m3','permuted_m3','required_fraction','if_base_is_projection_m3')])
    b=(json.dumps(r,indent=2,allow_nan=False)+'\n').encode()
    if a.verify:
        assert a.out.read_bytes()==b
    else:a.out.write_bytes(b)
    print(hashlib.sha256(b).hexdigest())

