"""Match four printed monitoring symbols to a later ground survey by the monument outline alone.

The four green symbols and the drill points never enter the fit. The drawing
has neither survey ticks nor a stated scale. This evaluates proximity only.
"""
import argparse
import json
import hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from PIL import Image
from forepaw_survey import parse

URL = 'https://www.xylem.com/siteassets/brand/ysi/resources/case-study/a579-ysi-level-scouts-monitor-groundwater-beneath-the-sphinx.pdf#page=2'
DOCUMENT = 'f7bd9b2f005de43e1f242d2f33e2a6e9d0f226e3664b7f72035995abcf79d254'
RASTER = 'eb40101f0f06ce3f59e6ab8ba6e38b91dc7e1d02b1ca088d3d0e6ecb86040e13'
OUT = Path(__file__).with_suffix('.json')
ORIGIN = np.array([500327.,99568.])
PINS = np.array([[369.,74.],[73.,144.],[254.,121.],[430.,239.]])
HEIGHTS = [20.492,20.480,20.505,20.193]


def drawing(file):
    # separate grey hatching from the adjacent labels with a two-pixel opening. Use no green marker for site registration.
    assert hashlib.sha256(file.read_bytes()).hexdigest()==RASTER
    im = np.asarray(Image.open(file).convert('RGB'),float)
    assert im.shape==(318,540,3)
    g = ndimage.gaussian_filter(im[:,:,1],.8)
    @lru_cache(maxsize=4)
    def distance(threshold):
        lab,n = ndimage.label(ndimage.binary_opening(g<threshold,iterations=2))
        blob = lab==np.argmax(np.bincount(lab.ravel())[1:])+1
        footprint = ndimage.binary_fill_holes(blob)
        assert 18000 < int(footprint.sum()) < 24500
        a = ndimage.distance_transform_edt(footprint)
        b = ndimage.distance_transform_edt(~footprint)
        return a-b-np.where(footprint,.5,-.5)
    return distance,im


def transform(par):
    t = par[:2]
    scale,theta = par[2:4]
    c,s = np.cos(theta),np.sin(theta)
    m = np.array([[c,-s],[s,c]])
    # positive y in the source image is downward
    sy, shear = (scale,0.) if len(par)==4 else par[4:]
    return t, m @ np.array([[scale,shear],[0.,-sy]])


def boundary(survey):
    points = {k:np.asarray(p[:2])-ORIGIN for k,p in survey.items() if 'Feature Description:  Sphinx baseline' in p[3]}
    assert len(points)==781
    coords=[]
    for k,a in points.items():
        if k+1 not in points:
            continue
        b = points[k+1]
        dist = np.linalg.norm(b-a)
        if dist>2 or dist<.02:
            continue
        coords.extend(np.linspace(a,b,int(np.ceil(dist/.2)),endpoint=False))
    # Give duplicate sections at most one vote per decimetre.
    coords=np.asarray(coords)
    return coords[np.unique(np.rint(coords*10),axis=0,return_index=True)[1]]


def locate_marks(im):
    pts=[]
    for x,y in PINS.astype(int):
        rr,cc=np.mgrid[y-5:y+6,x-5:x+6]
        rgb=im[rr,cc]
        w=np.maximum(rgb[:,:,1]-.5*(rgb[:,:,0]+rgb[:,:,2])-20.,0.)
        assert w.sum()>500.
        pts.append([(w*cc).sum()/w.sum(),(w*rr).sum()/w.sum()])
    pts=np.asarray(pts)
    assert np.max(abs(pts-PINS))<1.5
    return pts


def fit(distance,coords,model,region):
    # use one fitted shape and alternatives on the paws and the body. No site or height labels enter the residual.
    use = {'all':np.ones(len(coords),bool),'east':coords[:,0]>=0,'west':coords[:,0]<0}[region]
    initial = [246.,155.,4.48,-.115]
    if model=='affine':
        initial += [4.48,0.]
    def error(p):
        t,m=transform(p)
        ij=(coords@m.T+t)[:,::-1].T
        return ndimage.map_coordinates(distance,ij,order=1,mode='nearest')
    sol = least_squares(lambda p:error(p)[use], initial, loss='soft_l1', f_scale=1.75,
                        max_nfev=350, ftol=1.e-11, xtol=1.e-11, gtol=1.e-11)
    assert sol.success
    t,m=transform(sol.x)
    rms=np.sqrt(abs(np.linalg.det(m)))
    err=np.abs(error(sol.x))/rms
    return t,m,dict(origin_px=t.tolist(),matrix_px_per_m=m.tolist(),shape=model,region=region,
                    n_fit=int(use.sum()),all_median_abs_m=float(np.median(err)),all_p90_abs_m=float(np.quantile(err,.9)),
                    east_median_abs_m=float(np.median(err[coords[:,0]>=0])),west_median_abs_m=float(np.median(err[coords[:,0]<0])))


def nearest(t,m,px,holes):
    xy=(px-t)@np.linalg.inv(m).T+ORIGIN
    ans={}
    for i,p in enumerate(xy):
        q=sorted([[float(np.linalg.norm(p-h[:2])),k] for k,h in holes.items()])
        ans['PZ/S'+str(i+1)]=dict(EN_m=p.tolist(),nearest=q[:3],distance_to_film_candidate_m=float(np.linalg.norm(p-holes[20191][:2])),
            elevation_difference_nearest_m=float(HEIGHTS[i]-holes[q[0][1]][2]))
    return ans


def calculate(a):
    full=parse(a.survey,'survey')
    holes={k:np.asarray(v[:3]) for k,v in full.items() if 'Feature Description:  Drilling hole' in v[3]}
    assert len(holes)==21
    distance,im = drawing(a.drawing)
    marks=locate_marks(im)
    pts=boundary(full)
    fits=[]
    for threshold in (222,216,230):
        for model,region in [('similarity','all'),('affine','all'),('similarity','east'),('similarity','west')]:
            t,m,report=fit(distance(threshold),pts,model,region)
            ans=nearest(t,m,marks,holes)
            print(threshold,model,region,round(report['all_median_abs_m'],2),
                  [(r['nearest'][0][1],round(r['nearest'][0][0],2)) for r in ans.values()],
                  round(ans['PZ/S1']['distance_to_film_candidate_m'],2))
            fits.append(dict(**report,threshold=threshold,stations=ans))
    out=dict(source=URL,pdf=DOCUMENT,jpeg=RASTER,figure='pdfimages -f 2 -l 2 -j, first JPEG',
             limit='Schematic proximity. The printed elevations may use a different measuring point or origin. A drill feature has no date in the match.',
             orientation='Pixels from top left at zero. Local grid in east, north order. EN coordinates are measured for holes and fitted for marks.',
             survey_origin_EN=ORIGIN.tolist(),survey_holes_ENH_m={str(k):p.tolist() for k,p in holes.items()},
             symbol_xy=marks.tolist(),height_labels=HEIGHTS,nearest_columns=['metres','survey number'],fits=fits)
    return json.loads(json.dumps(out,allow_nan=False),parse_float=lambda v:round(float(v),4))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('survey')
    p.add_argument('drawing',type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--show',action='store_true')
    args=p.parse_args()
    data=calculate(args)
    if args.check:
        assert data==json.loads(OUT.read_bytes())
    elif not args.show:
        with OUT.open('x') as f:
            f.write(json.dumps(data,indent=2,allow_nan=False)+'\n')
    if not args.show:print(hashlib.sha256(OUT.read_bytes()).hexdigest())
