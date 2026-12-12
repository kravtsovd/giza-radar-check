"""Do the annotated Osiris rooms transfer to another placement and date?"""
from x50 import np, Path, json, HERE, LINE, xyz, check, DESIGN
from score_line import write
from rings import PLAN as ANNOTATIONS
from matplotlib import colormaps
from scipy.spatial import cKDTree
import argparse
from PIL import Image

PLAN=json.loads((HERE/'transfer_design.json').read_text())
STEP=.25

def load_img(src,item):
    label,key,l,r,t,b,u,v,extent,model=item
    if isinstance(key,int):
        desc=ANNOTATIONS['urls'][{18:1,19:2}[key]]
        img=src/desc['link'].split('/')[-1]
        check(img,desc['sha256'])
    else:
        img=src/(key+'.jpg')
        check(img,PLAN['hashes'][key])
    data=np.array(Image.open(img).convert('RGB'))
    z=np.arange(STEP/2,extent,STEP)
    cols=np.floor(l+(r-l)*(np.arange(149)-u)/(v-u)).astype(int)
    cols=np.clip(cols,int(np.ceil(l))+1,int(r)-2)
    rows=np.floor(t+(b-t)*z/extent).astype(int)
    px=np.median(np.stack([data[cols[:,None]*0+rows,cols[:,None]+dx] for dx in (-1,0,1)]),axis=0)
    lut=colormaps['magma'](np.linspace(0,1,256))[:,:3]*255
    _,code=cKDTree(lut).query(px,workers=1)
    def scores(thresh):
        return np.where((px.max(2)>thresh)&(np.ptp(px,axis=2)>=5),code/255.,0)
    return z,scores

def table(a,z,shape):
    template=DESIGN['benchmark'][shape]
    below=min(t for _,_,t,_ in template)
    above=max(b for _,_,_,b in template)
    shift=np.arange(-np.floor(2*below),np.floor(2*(z[-1]+STEP/2-above))+1)/2
    shift=np.r_[0.,shift[abs(shift)>=3]]
    dxs=np.arange(-min(l for l,_,_,_ in template),149-max(r for _,r,_,_ in template))
    rows=[]
    for l,r,t,b in template:
        zi=np.flatnonzero((z>=t)&(z<=b))[None,:]+np.rint(shift[:,None]/STEP).astype(int)
        assert zi.min()>=0 and zi.max()<len(z)
        col=a[:,zi].mean(-1)
        data=np.stack([col[k+l:k+r+1].mean(0) for k in dxs])
        rows.append(data)
    score=np.stack(rows).mean(0)
    def place(dx):
        ix=int(np.flatnonzero(dxs==dx)[0])
        n=int((score[:,0]>=score[ix,0]).sum()-1)
        k=int((score[ix,1:]>=score[ix,0]).sum())
        lev=[float(u[ix,0]) for u in rows]
        med=[float(np.median(u[:,0])) for u in rows]
        return dict(dx=int(dx),total=float(score[ix,0]),level_scores=lev,other_positions_ge=n,
                    other_depths_ge=k,level_medians=med,all_above=all(v>w for v,w in zip(lev,med)))
    best=place(dxs[score[:,0].argmax()])
    free=score.max(0)
    nz=int((free[1:]>=free[0]).sum())
    chosen=place(-22 if shape=='B' else 0)
    def passes(p):
        return p['other_positions_ge']<=.05*(len(dxs)-1) and nz<=.05*(len(shift)-1) and p['all_above']
    a0,a22=place(0),place(-22)
    return dict(alternative_positions=len(dxs)-1,alternative_depths=len(shift)-1,at_0=a0,at_minus_22=a22,best=best,
                free_depth_others_ge=nz,free_best_z=float(shift[free.argmax()]),passes_0=passes(a0),
                passes_minus_22=passes(a22),pass_best=passes(best),x_offsets=dxs.tolist(),score_at_depth=score[:,0].tolist(),
                depth_offsets=shift.tolist(),best_horizontal_at_each=free.tolist())

def sight(heading,incidence):
    # Right-looking. A positive height residual moves the imaged point
    # toward the sensor when projected at the wrong elevation.
    a,b=LINE[:,:3]
    lat,lon=np.radians(a[:2])
    north=np.array([-np.sin(lat)*np.cos(lon),-np.sin(lat)*np.sin(lon),np.cos(lat)])
    east=np.array([-np.sin(lon),np.cos(lon),0.])
    line_dir=np.stack([east,north])@(xyz(b)-xyz(a))
    line_dir/=np.linalg.norm(line_dir)
    angle=np.radians(heading+90)
    look=np.array([np.sin(angle),np.cos(angle)])
    along=float(line_dir@look)
    cross=float(np.array([-line_dir[1],line_dir[0]])@look)
    vector=-np.array([along,cross])/np.tan(np.radians(incidence))
    return dict(heading=heading,incidence=incidence,line_unit_EN=line_dir.tolist(),look_EN=look.tolist(),
                line_cosine=along,position_per_height=float(vector[0]),cross_per_height=float(vector[1]))

def projected(descriptor,offset):
    h=offset/descriptor['position_per_height']
    uy=descriptor['cross_per_height']*h
    return dict(hae_error_to_match_along=float(h),cross_offset=float(uy))

def geometry(rings):
    first=sight(348.9,20.81)
    second=sight(190.2,35.48)
    offsets=rings['tests']['12']['templates']['B']['all']
    dx=float(np.mean([row['center_dp'] for row in offsets]))
    derived=projected(first,dx)
    h=derived['hae_error_to_match_along']
    return {'X33':first,'X50':second,'required':derived,'each_level':[projected(first,o['center_dp']) for o in offsets],
            'literal_depth_only_X33_dp':[-first['position_per_height']*np.mean(m[2:]) for m in DESIGN['benchmark']['B']],
            'same_height_mismatch_X50_dp':float(second['position_per_height']*h),
            'same_height_mismatch_X50_cross':float(second['cross_per_height']*h),
            'note':'Only the straight sight-line geometry of an imaging error. Vibration at a surface is not an echo at the void. No shared 9 m bias is measured.'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--photos',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    args=p.parse_args()
    h,filename=(HERE/'transfer_design.sha256').read_text().split()
    check(HERE/filename,h)
    rings=json.loads((args.work/'rings.json').read_text())
    geom=geometry(rings)
    out={'projection':geom,'data':{}}
    print('hypothetical geometric effect',geom['required'],geom['same_height_mismatch_X50_dp'])
    for item in PLAN['plates']:
        label,template=item[0],item[-1]
        z,screen=load_img(args.photos,item)
        data={}
        for cut in (12,6,18,24):
            scores=screen(cut)
            values={model:table(scores,z,model) for model in (template,'C')}
            data[str(cut)]=values
        out['data'][label]=data
        u=data['12'][template]
        print(label,template,'rank0',u['at_0']['other_positions_ge']+1,'rank-22',u['at_minus_22']['other_positions_ge']+1,
              'best',u['best']['dx'],'z',u['free_depth_others_ge'],u['alternative_depths'],'passes',u['passes_0'],u['passes_minus_22'])
    write(args.work/'transfer.json',out)

if __name__=='__main__':main()
