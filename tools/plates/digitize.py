"""Digitize the June technical slides. Protocol and raw links in display_plan.json.

Run on supplied frames only. No local analyst measurements enter the video,
and no part of the footage is redistributed by this program.
"""
from pathlib import Path
from itertools import product,combinations
import argparse
import json
import hashlib
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from PIL import Image

HERE=Path(__file__).resolve().parent
FILE=HERE/'display_plan.json'
PLAN=json.loads(FILE.read_text())

def read(files,p,default):
    sec=p['second']
    im=Image.open(files/f'full-{sec}.png').convert('RGB')
    if im.size!=(1920,1080):raise ValueError('Use full 1920 x 1080 frames.')
    a=np.array(im)
    x,y=p.get('crop_origin',default)
    return a[y:,x:].astype(float),hashlib.sha256(a.tobytes()).hexdigest()

def sample(a,rect,ny=240,nx=120):
    l,t,r,b=rect
    y=np.linspace(.02,.98,ny)*(b-t)+t
    x=np.linspace(.02,.98,nx)*(r-l)+l
    coords=np.meshgrid(y,x,indexing='ij')
    if a.ndim==2:return ndimage.map_coordinates(a,coords,order=1)
    return np.stack([ndimage.map_coordinates(v,coords,order=1) for v in a.transpose(2,0,1)],axis=2)

def corr(x,y):
    a=np.asarray(x)-np.mean(x)
    b=np.asarray(y)-np.mean(y)
    return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()))

def high(x):
    return x-ndimage.gaussian_filter(x,5.)

def pair(a,b):
    x,y=high(a),high(b)
    base=corr(x,y)
    controls=np.array([corr(x,np.roll(y,j,axis=1)) for j in range(4,a.shape[1]-3)])
    return dict(pearson=corr(a,b),spearman=corr(rankdata(a),rankdata(b)),
                residual=base,flipped=corr(x,y[:,::-1]),
                rotated_controls=len(controls),at_least=int((controls>=base).sum()),
                strongest_control=float(controls.max()))

def flin(y,top,bottom):
    return (y-top)*1200/(bottom-top)

def metric(ticks):
    a,b,c=[t[0] for t in ticks]
    mids=[flin(b+j,a+i,c+k) for i,j,k in product([-2.,2.],repeat=3)]
    linear=flin(b,a,c)
    return dict(linear_at_middle=linear,printed=ticks[1][1],
                label_minus_linear=ticks[1][1]-linear,
                range_two_pixels=[min(mids),max(mids)],
                interval_scales_m_per_frame_row=[650/(b-a),550/(c-b)])

def markings(p):
    a,b,c=[t[0] for t in p['ticks']]
    top,bottom=p['panels'][0][1::2]
    y0,y1=p['rgb'][1::2]
    out={}
    for label,rows in p['marks'].items():
        k=(np.array(rows)-top)/(bottom-top)
        projected=y0+(y1-y0)*k
        through=np.where(projected<=b,(projected-a)*650/(b-a),650+(projected-b)*550/(c-b))
        out[label]={'axis_fraction':k.tolist(),'composite_rows':projected.tolist(),
                    'end_labels_m':flin(projected,a,c).tolist(),
                    'piecewise_m':through.tolist(),'image_bounds_m':(1200*k).tolist()}
    return out

def plots(frame,p):
    x,y0,y1=p['bar']
    scale=np.median(frame[y0:y1+1,x-2:x+3],axis=1)
    tree=cKDTree(scale)
    def decode(box):
        a=sample(frame,box)
        delta,row=tree.query(a.reshape(-1,3),workers=1)
        return 1-row.reshape(a.shape[:2])/(len(scale)-1),np.percentile(delta,[50,95]).tolist()
    stack=[decode(box) for box in p['panels']]
    maps=[s[0] for s in stack]
    names='HVO'
    higher=sample(frame,p['rgb'])
    bright=higher.mean(axis=-1)
    comparisons={}
    for i,j in combinations(range(3),2):
        m=pair(maps[i],maps[j])
        shifts=[]
        for dx,dy in product([-1,0,1],repeat=2):
            bounds=np.array(p['panels'][j])+[dx,dy,dx,dy]
            y=decode(bounds)[0]
            shifts.append(corr(high(maps[i]),high(y)))
        m['one_pixel_residual_range']=[min(shifts),max(shifts)]
        comparisons[names[i]+names[j]]=m
    top={name:pair(m,bright) for name,m in zip(names,maps)}
    for i,name in enumerate(names):
        top[name]['residual_by_rgb']=[corr(high(maps[i]),high(c)) for c in higher.transpose(2,0,1)]
    return dict(second=p['second'],name=p['name'],scale=metric(p['ticks']),circles=markings(p),
        colorbar_distance_median_p95=[e for _,e in stack],maps=comparisons,composite=top)

def spiral(im,p):
    a,b=[sample(im,r,ny=310,nx=90) for r in p['panels']]
    idx=np.arange(90)
    outer=(idx<22)|(idx>=68)
    def assess(dx):
        valid=(idx+dx<90)&(idx+dx>=0)
        u,v=a[:,valid],b[:,idx[valid]+dx]
        return np.median(np.linalg.norm(u-v,axis=2)[:,outer[valid]])
    dx=int(np.argmin([assess(i) for i in range(-6,7)]))-6
    valid=(idx+dx<90)&(idx+dx>=0)
    out={'alignment_grid_columns':dx,'diagnostic':'Black strokes need all three channels dark. Color agreement is a graphics test.'}
    for name,roi in [('outside',outer),('center',~outer)]:
        keep=roi&valid
        u,v=a[:,keep],b[:,idx[keep]+dx]
        ba,bb=u.max(axis=2),v.max(axis=2)
        delta=np.linalg.norm(u-v,axis=2)
        sel=(ba>95)&(bb>95)
        out[name]=dict(points=int(sel.size),color_correlation=corr(u,v),
            median_rgb_distance=float(np.median(delta)),n_clear=int(sel.sum()),
            clear_color_correlation=corr(u[sel],v[sel]),clear_median_rgb_distance=float(np.median(delta[sel])),
            stroke_tests={str(t):dict(d=int((ba<t).sum()),e=int((bb<t).sum()),common=int(((ba<t)&(bb<t)).sum()))
                          for t in [35,55,75,95]})
    return out

def triangle(p):
    v=np.array(list(p['vertices'].values()),float)
    samples=np.random.default_rng(11586).uniform(-3,3,size=(10000,*v.shape))
    z=np.concatenate((v[None],v+samples),axis=0)
    left,corner1,upper,cross,lower,corner2,right=z.transpose(1,0,2)
    A,B,C,D,E,F,G,H=(corner1-left,corner2-right,upper-corner1,lower-corner2,
                     lower-cross,upper-cross,cross-left,cross-right)
    def length(d):
        return np.linalg.norm(d,axis=1)
    def angle(x,y):
        k=(x*y).sum(axis=1)/(length(x)*length(y))
        return np.rad2deg(np.arccos(np.minimum(abs(k),1.)))
    def receipt(a):
        return dict(measured=float(a[0]),click_95=np.percentile(a[1:],[2.5,97.5]).tolist())
    sides={name:receipt(length(t)) for name,t in zip('ABCDEFGH',(A,B,C,D,E,F,G,H))}
    angles={name:[receipt(angle(a,b)),receipt(angle(c,d)),receipt(angle(a,b)-angle(c,d))]
            for name,a,b,c,d in [('alpha12',A,G,B,H),('alpha34',A,C,B,D),('alpha56',C,F,D,E)]}
    ratios={name:receipt(length(a)*length(d)/(length(b)*length(c))-1)
            for name,a,b,c,d in [('A_C_over_B_D_minus_one',A,C,B,D),('G_A_over_H_B_minus_one',G,A,H,B)]}
    ratios['E_over_F_minus_one']=receipt(length(E)/length(F)-1)
    return dict(lengths_px=sides,ratio_error=ratios,angle_pairs_and_differences_deg=angles,
                departure_from_parallel_deg=dict(AB=receipt(angle(A,B)),CD=receipt(angle(C,D)),
                                                  GH=receipt(angle(G,H)),EF=receipt(angle(E,F))))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    locked=(HERE/'display_plan.sha256').read_text().split()[0]
    if hashlib.sha256(FILE.read_bytes()).hexdigest()!=locked:raise ValueError('Changed figure coordinates')
    results=dict(source=PLAN['url'],plan_sha256=locked,frame_rgb_sha256={},panels=[])
    for p in PLAN['plates']+[PLAN['spiral'],PLAN['geometry']]:
        second=p['second']
        frame,h=read(args.frames,p,PLAN['crop_origin'])
        results['frame_rgb_sha256'][str(second)]=h
        if 'bar' in p:
            record=plots(frame,p)
            results['panels'].append(record)
            print(second,'middle',round(record['scale']['linear_at_middle'],1),'raw and residual',
                  [(key,round(v['pearson'],3),round(v['residual'],3)) for key,v in record['maps'].items()])
        elif 'vertices' in p:
            results['geometry']=triangle(p)
        else:
            results['spiral']=spiral(frame,p)
    results['limits']=['Only displayed plot coordinates were measured.',
        'The outer labels need not be fitted ticks. Text may be offset to make it readable.',
        'Matching features do not establish independent observations.',
        'A drawn curve is not a tomographic sample. None of these graphics supplies calibrated shaft depths.']
    args.out.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main()

