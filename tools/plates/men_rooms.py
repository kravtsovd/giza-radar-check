"""Display checks and near-verbatim cue timings are in men_rooms_plan.json.
See also display_pair_plan.json and water_plan.json. Frames remain with the video owners.
"""
from itertools import product
from pathlib import Path
from argparse import ArgumentParser
import json
import cv2,numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from display import PLAN as slides, HERE, align,palette,crop,textures,direction,screen,convert,sha,unpack,norm,HVO
from water_words import locate,frames,src
cv2.setNumThreads(1)
pfile=HERE/'men_rooms_plan.json'
assert sha(pfile)=='5f80529ccab8315c53c730b29089b4d3a80cf4c167024918f93ef2303defcafa'
plan=json.loads(pfile.read_bytes())
shown=slides['Menkaure']
pair=HERE/'display_results.json'
assert sha(pair)==plan['display_sha256']
links=json.loads(pair.read_bytes())['sites']['Menkaure']['links']
assert all(links['rgb_'+k]['passes'] for k in HVO)
def read(p,meta):
    if sha(p)!=meta['sha256']:raise ValueError('Source changed')
    return np.asarray(Image.open(p).convert('RGB'),float)
def meter(y,ticks):
    w,m,f=ticks
    a=650*(y-w)/(m-w)
    b=650+550*(y-m)/(f-m)
    return dict(piecewise=a if y<=m else b,endpoints=1200*(y-w)/(f-w),upper_pair=a,lower_pair=b)
def envelope(y):
    # endpoint extrema are sufficient on each side of the shared tick for ordered labels.
    r=shown['composite']
    t=np.array(shown['ticks']['rgb'])
    u=[]
    for offsets in product([-6,6],repeat=3):
        for z in [-.02,.02]:
            u.extend(meter(y+z*(r[3]-r[1]-1),t+offsets).values())
    return [min(u),max(u)]
def express(key,xy):
    x,y=xy
    r=shown['composite']
    if key=='rgb':
        h=y;idx=None;X=x
    else:
        j=HVO.index(key)
        b=shown['channel'][j];t=shown['ticks']
        out=np.polyfit(t['hvo'][j],t['step']*np.arange(1,len(t['hvo'][j])+1),1)
        idx=np.polyval(out,y)
        trans=links['rgb_'+key]['affine']
        a,k=direction(trans)
        h=screen((convert(y,b)-k)/a,r)
        X=r[0]+((((x-b[0])/(b[2]-b[0]-1))-.5-trans[2])/trans[0]+.5)*(r[2]-r[0]-1)
    return dict(raw=xy,printed_height_index=idx,rgb_x=X,rgb_y=h,
                metres=meter(h,shown['ticks']['rgb']),stress=envelope(h),
                rgb_offset_from_1200_px=h-shown['ticks']['rgb'][-1])
def peaks(rgb,hvo):
    found={}
    for j,key in enumerate([*HVO,'rgb']):
        if key=='rgb':
            b=shown['composite'];m=crop(rgb,b).mean(2)/255
        else:
            b=shown['channel'][j];m=palette(hvo,b,shown['bars'][j])[0][0]
        yy,xx=np.mgrid[0:1:complex(0,m.shape[0]),0:1:complex(0,m.shape[1])]
        found[key]={}
        for sigma in [1,2,4]:
            f=gaussian_filter(m,float(sigma))
            row={}
            for name,(x,y,a,c) in plan['targets'].items():
                region=(xx>=x)&(xx<=a)&(yy>=y)&(yy<=c)
                i,k=np.unravel_index(np.argmax(np.where(region,f,-np.inf)),m.shape)
                edge_px=np.min([(xx[i,k]-x)*(m.shape[1]-1),(a-xx[i,k])*(m.shape[1]-1),
                                (yy[i,k]-y)*(m.shape[0]-1),(c-yy[i,k])*(m.shape[0]-1)])
                row[name]=dict(**express(key,[b[0]+k,b[1]+i]),value=f[i,k],margin_px=edge_px)
            found[key][sigma]=row
    return found
def matches(rgb,hvo,photo,meta):
    check={}
    for key in ['rgb','V']:
        a=crop(rgb,shown['composite']) if key=='rgb' else crop(hvo,shown['channel'][1])
        h,w=a.shape[:2]
        T=cv2.getPerspectiveTransform(np.float32(meta[key]),np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]))
        b=cv2.warpPerspective(photo,T,(w,h))
        field=lambda z:z.mean(2) if key=='rgb' else z[:,:,0]-z[:,:,2]
        r=align(textures(field(a)),textures(field(b)))
        c=max(r['lower']['controls'].values())
        r.update(strongest=c,passes=r['lower']['texture']>max(c,.35))
        check[key]=r
    return check
def track(clip,still,peaks):
    marker=plan['frames']['mouse']
    a,b=plan['cursor']['interval'];x,y=marker['cross']
    rect=[668,578,1740,961]
    frame=list(frames(clip,a,b,rect))
    assert len(frame)==360 and abs(frame[0][0]-a)<.01
    i,j=rect[:2]
    # Use the stopped frame and unrescaled luma to avoid a studio-range offset against the clip.
    reference=next(frames(clip,3410.8,3410.9,rect))[1]
    rgb=cv2.cvtColor(crop(still.astype('uint8'),rect),cv2.COLOR_RGB2GRAY)
    r0=norm(reference.astype(float),rgb.astype(float))
    assert r0>.985
    def change(z):
        v=cv2.absdiff(z,reference)
        v[v<32]=0
        return v
    cx=x-i;cy=y-j
    template=change(min(frame,key=lambda u:abs(u[0]-marker['t']))[1])[cy-16:cy+17,cx-13:cx+14]
    assert template.shape==(33,27) and np.sum(template>0)>=80
    rows=[]
    Y,X=np.indices(reference.shape)
    pc={name:peaks['H'][2][name]['raw'] for name in plan['targets']}
    for t,f in frame:
        px,py,n,runner=locate(f,reference,i,j)
        d=change(f)
        _,r,_,(l,v)=cv2.minMaxLoc(cv2.matchTemplate(d,template,cv2.TM_CCORR_NORMED))
        u=l+13+i;w=v+16+j
        away=((X[::4,::4]-l-13)**2+(Y[::4,::4]-v-16)**2)>35**2
        static=norm(reference[::4,::4][away].astype(float),f[::4,::4][away].astype(float))
        dist=np.hypot(px-u,py-w)
        ok=static>.95 and n>80 and runner>=1.4 and r>.65 and dist<=7
        entry=dict(t=t,ok=ok,static=static,pixels=n,ratio=runner,template=r,disagreement_px=dist)
        if ok:
            key=next((k for k,(x,y,m,h) in zip(HVO,shown['channel']) if x<=u<m and y<=w<h),None)
            entry.update(panel=key,xy=[u,w])
            if key:
                entry.update(position=express(key,[u,w]),distance_px={key2:[np.hypot(u-x,w-y),w-y] for key2,(x,y) in
                    ((z,peaks[key][2][z]['raw']) for z in pc)})
        rows.append(entry)
    def summarize(seq):
        avail=[s for s in seq if s.get('panel')]
        near=[s for s in avail if s['panel']=='H']
        ret=dict(frames=len(seq),pass_tracking=sum(s['ok']for s in seq),on_panel=len(avail),H=len(near))
        if not near:return ret
        ret.update(position_p05_50_95=np.percentile([s['xy']for s in near],[5,50,95],axis=0),
            depth_p05_50_95=np.percentile([s['position']['metres']['piecewise']for s in near],[5,50,95]),
            closest={k:dict(within_15=sum(s['distance_px'][k][0]<=15 for s in near),
                median_distance=np.median([s['distance_px'][k][0]for s in near]),
                median_vertical_difference=np.median([s['distance_px'][k][1]for s in near]))for k in pc})
        return ret
    marks=[dict(cue=t,nearest=min(rows,key=lambda s:abs(s['t']-t)),
                windows={str(span):summarize([s for s in rows if abs(s['t']-t)<=span+1e-5]) for span in [.5,1.]})for t in plan['cursor']['words']]
    return dict(ref_corr=r0,all=summarize(rows),markers=marks,rows=rows)
def main(files):
    rgb=read(files.rgb,slides['sources']['menRGB'])
    hvo=read(files.hvo,slides['sources']['menHVO'])
    assert sha(files.clip)==src['sha256']
    meta={**plan['frames'],**extras['frames']}
    allshots={k:read(getattr(files,k),r)for k,r in meta.items()}
    pairs={k:matches(rgb,hvo,allshots[k],r) for k,r in meta.items()if 'V'in r}
    locs=peaks(rgb,hvo)
    moves=track(files.clip,hvo,locs)
    record=dict(plan=sha(pfile),extra=sha(extra),program=sha(Path(__file__)),
        dependencies={k:sha(HERE/k)for k in ['display.py','display_pair_plan.json','water_words.py','water_plan.json','relabel.py']},
        check=pairs,readings=locs,track=moves,
        limit='Gestures, plot indices, registered visual peaks and two spoken depths. The hand and display labels are not survey control points. The correspondence of these features with physical objects or with an identical room referent is unknown.')
    files.out.write_text(json.dumps(record,default=unpack,indent=1,allow_nan=False)+'\n')
    print(sha(files.out),moves['all'])
extra=HERE/'men_rooms_extra.json'
extras=json.loads(extra.read_bytes())
if __name__=='__main__':
    p=ArgumentParser()
    for k in ['clip','hvo','rgb','out',*plan['frames'],*extras['frames']]:
        p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())

