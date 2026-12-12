"""Do the two preprints picture independent data?
Read publisher PDFs without exporting the images. See inventory_plan.json.
"""
from pathlib import Path
from io import BytesIO
import argparse
import hashlib
import json
import fitz
import numpy as np
from scipy import ndimage as nd
from scipy.optimize import minimize
from PIL import Image
from levels import corr,sha

HERE=Path(__file__).resolve().parent
PLAN=HERE/'inventory_plan.json'
P=json.loads(PLAN.read_text())
def image(doc,page):
    q=doc[page-1]
    im,=q.get_images()
    place,=q.get_image_rects(im[0])
    item=doc.extract_image(im[0])['image']
    rgb=np.asarray(Image.open(BytesIO(item)).convert('RGB'),float)
    rect,=[v['rect'] for v in q.get_drawings() if v['type']=='s' and v['rect'].width>15]
    u,v=np.array([place.x0,place.y0]),np.array([place.width,place.height])
    bb=np.array([[rect.x0,rect.y0],[rect.x1,rect.y1]])
    pix=(bb-u)/v*np.array(rgb.shape[1::-1])
    return dict(oval_px=pix,shape=rgb.shape[:2],sha256=hashlib.sha256(item).hexdigest()),rgb

def register(a,b):
    # Fit the left 400 columns of March. The horizontal interval from
    # 400 through the last full column is excluded from the fit.
    def sample(z,pt,x,y):
        u,v,s,t=pt
        return np.array([nd.map_coordinates(z[:,:,c],(s*y+t,u*x+v),order=1,mode='nearest') for c in range(3)]).transpose(1,2,0)
    def match(x,y,a,b):
        t=b[y,x].astype(float)
        def objective(k):
            q=sample(a,k,x,y)
            return np.mean((q-t)**2)
        return objective
    y,x=np.mgrid[4:b.shape[0]-4:3,4:400:3]
    init=[.97,221.,.95,141.]
    for s in [7.,2.,.65]:
        smooth=lambda z:nd.gaussian_filter(z,(s,s,0))
        fn=match(x,y,smooth(a),smooth(b))
        k=minimize(fn,init,method='Powell',bounds=[(.8,1.2),(170.,260.),(.70,1.18),(95.,180.)],
            options={'xtol':1.e-7,'ftol':1.e-8})
        init=k.x
    stats=[]
    for lo,hi in [(4,400),(400,b.shape[1]-4)]:
        y,x=np.mgrid[4:b.shape[0]-4:2,lo:hi:2]
        r=sample(a,init,x,y)
        q=b[y,x]
        stats.append(dict(pearson_rgb=corr(r,q),pearson_channels=[corr(r[:,:,i],q[:,:,i]) for i in range(3)],
                 rms_rgb=np.mean((r-q)**2)**.5,
                 offsets=[corr(sample(a,init,x+u,y+v),q) for u,v in [(20,0),(-20,0),(0,20),(0,-20)]]))
    return init,stats

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    z=ap.parse_args()
    records={}
    for kind,src in P['sources'].items():
        if 'file' not in src:continue
        p=z.folder/src['file']
        if sha(p)!=src['sha256']:raise ValueError(p.name)
        with fitz.open(p) as f:
            if kind=='hawass':continue
            records[kind]=image(f,src['page'])
    a,r=records['jan']
    b,t=records['mar']
    mp,stats=register(r,t)
    new=b['oval_px']*mp[::2]+mp[1::2]
    reg=json.loads((HERE/'levels_results.json').read_text())
    j=np.asarray(reg['sources']['figure6']['map_master_to_other'])
    m=np.asarray(reg['sources']['may']['map_master_to_other'])
    wide=(a['oval_px']-j[1::2])/j[::2]
    may=wide*m[::2]+m[1::2]
    level2=json.loads((HERE/'extension_results.json').read_text())['measured']['centers_y'][1]
    out=dict(plan=sha(PLAN),jan=a,mar=b,mar_to_jan=mp,left=stats[0],right=stats[1],
             march_mark_in_january_px=new,january_mark_in_master_px=wide,january_mark_in_may_crop_px=may,
             may_circle2_center_y=level2,may_minus_january_px=level2-may[:,1].mean(),
             excavation_boxes_m3={n:float(np.prod(v)/1.e6) for n,v in P['dimensions_cm'].items()},
             finding='The claim of only two documented finds conflicts with at least three described individually. Two large objects could be a narrower target. Neither figure establishes the count on the collection date or the horizontal layout of the radar slice.')
    (HERE/'inventory_results.json').write_text(json.dumps(out,default=lambda a:a.tolist(),indent=2,allow_nan=False)+'\n')
    print(mp,stats[0]['pearson_rgb'],stats[1]['pearson_rgb'],stats[1]['rms_rgb'],stats[1]['offsets'])
    print('January',a['oval_px'],'March placed',new,'May mapped',may,'May level 2',level2)
    print(out['excavation_boxes_m3'])
if __name__=='__main__':main()
