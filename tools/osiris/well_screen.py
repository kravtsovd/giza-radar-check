"""Read the display rulers and candidate lines of the old Osiris film.
Use a directory with official-title frames in RfHdbyUdVMA and RzADEhrnKAc subdirectories,
each image named by six-digit whole second, plus .jpg. well_screen.json specifies the captures.
The published numeric result also contains the fits needed for the geometry-only check.
"""
from pathlib import Path
import argparse,hashlib,json,math
import numpy as np
from scipy import ndimage
from scipy.optimize import minimize
from PIL import Image

# keep coordinate ticks and depth conversion separate from any choice of wave speed.
HERE=Path(__file__).resolve().parent
META=HERE/'well_screen.json'
P=json.loads(META.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def world(spec):
    coeff=[];rhs=[]
    for (x,y),(a,b) in zip(spec['corners'],[(0,0),(1,0),(1,1),(0,1)]):
        coeff+=[[x,y,1,0,0,0,-x*a,-y*a],[0,0,0,x,y,1,-x*b,-y*b]]
        rhs+=[a,b]
    t=np.r_[np.linalg.solve(coeff,rhs),1].reshape(3,3)
    def project(points):
        a=np.asarray(points,dtype=float)
        out=np.c_[a,np.ones(len(a))]@t.T
        return out[:,:2]/out[:,2:]
    tx=project(spec['x_ticks'])[:,0]
    tz=project(spec['y_ticks'])[:,1]
    px=np.polyfit(tx,np.arange(1,6),1);pz=np.polyfit(tz,np.arange(4),1)
    def apply(points):
        uv=project(points)
        return np.stack([np.polyval(px,uv[:,0]),np.polyval(pz,uv[:,1])],axis=1)
    tips=apply(spec['finger'])
    extreme=[]
    if len(tips)>1:
        for s in [-1,1]:
            dx=s*P['finger_pick_shift_px']
            pair=apply(np.array(spec['finger'])+np.array([[-dx,0],[dx,0]]))
            extreme.append(float(pair[1,0]-pair[0,0]))
    info=dict(plane=t.tolist(),top_fit=px.tolist(),right_fit=pz.tolist(),top_max_residual_ticks=float(max(abs(np.polyval(px,tx)-np.arange(1,6)))),
              right_max_residual_units=float(max(abs(np.polyval(pz,tz)-np.arange(4)))),finger_readings_tick_unit=tips.tolist(),
              finger_delta_tick=float(tips[1,0]-tips[0,0]) if extreme else None,finger_horizontal_pick_envelope_ticks=extreme,
              screen_top_and_bottom_units=[float(pz[1]),float(pz.sum())])
    return apply,info

def frames(folder,spec,key,receipts):
    group='RfHdbyUdVMA' if key=='seconds' else 'RzADEhrnKAc'
    size=P['source_size' if key=='seconds' else 'reprise_size']
    images=[]
    for t in spec[key]:
        f=folder/group/f'{t:06d}.jpg'
        im=Image.open(f)
        assert list(im.size)==size
        receipts.append(dict(clip=group,second=t,sha256=sha(f)))
        images.append(np.array(im.convert('L'),float))
    return np.stack(images)

def whiten(a):
    return a-ndimage.gaussian_filter(a,4.)

def corr(a,b):
    a=a-a.mean();b=b-b.mean()
    return float((a*b).mean()/((a*a).mean()*(b*b).mean())**.5)

def register(original,repeat,rect,scale,dx,dy):
    xa,xb,ya,yb=rect
    b=whiten(repeat)
    y,x=np.mgrid[ya:yb:2,xa:xb:2]
    v=whiten(original)[y,x]
    def loss(p):
        mx,my,sx,sy=p
        h=ndimage.map_coordinates(b,[(scale+sy*.001)*y+my,(scale+sx*.001)*x+mx],order=1)
        return -corr(v,h)
    fit=minimize(loss,[dx,dy,0,0],method='Powell',bounds=[(dx-8,dx+8),(dy-8,dy+8),(-35,35),(-25,25)],
                 options={'xtol':1e-4,'ftol':1e-7})
    ox,oy,sx,sy=fit.x
    return dict(r=float(-fit.fun),transform=[float(ox),float(oy),scale+.001*float(sx),scale+.001*float(sy)])

def traces(screen,box,method):
    lo,hi=box['x']
    y0,y1=box['yc']
    x=np.arange(lo,hi+1)
    xc=(lo+hi)/2
    z=np.asarray(screen,dtype=float)
    low=ndimage.gaussian_filter1d(z,6,axis=0)
    if method=='dark': signal=low-ndimage.gaussian_filter1d(z,.7,axis=0)
    elif method=='absolute':signal=ndimage.gaussian_filter1d(abs(low-z),1.,axis=0)
    else:signal=abs(ndimage.gaussian_filter1d(z,1.,axis=0,order=1))
    # Interpolate line response at quarter-pixel vertical intervals, including each adjacent cycle.
    slope=np.arange(-120,81)/100
    intercept=np.arange(4*y0,4*y1+1)/4
    scores=np.empty((len(slope),len(intercept)))
    for i,g in enumerate(slope):
        rows=intercept[:,None]+g*(x-xc)
        k=np.floor(rows).astype(int)
        frac=rows-k
        vals=(1-frac)*signal[k,x]+frac*signal[k+1,x]
        scores[i]=vals.mean(1)
    results=[]
    for j in range(3):
        i,l=np.unravel_index(np.argmax(scores),scores.shape)
        results.append(dict(intercept=float(intercept[l]),slope=float(slope[i]),response=float(scores[i,l])))
        scores[abs(slope-slope[i])<.07]=-np.inf
    return results

def geometry(box,mode):
    x0,x1=box['x']
    mid=mode['intercept'];h=mode['slope']*(x1-x0)/2
    ends=[[x0,mid-h],[x1,mid+h]]
    warp,_=world(P['frames']['B'])
    a,b=warp(ends)
    g=abs(float((b[1]-a[1])/(b[0]-a[0])))
    return dict(ends_px=ends,readings=[a.tolist(),b.tolist()],absolute_vertical_per_tick=g,
        equal_unit_geometric_angle_deg=math.degrees(math.atan(g)),equal_unit_zero_offset_angle_deg=math.degrees(math.asin(g)) if g<=1 else None,
        along_units_per_tick_for_25_geom=g/math.tan(math.radians(25)),along_units_per_tick_for_25_zero_offset=g/math.sin(math.radians(25)))

def run(folder):
    data={};copies={};receipts=[];info={};comparisons={}
    region=[96,498,116,203]
    for k,spec in P['frames'].items():
        data[k]=frames(folder,spec,'seconds',receipts)
        copies[k]=frames(folder,spec,'rep',receipts)
        _,info[k]=world(spec)
        comparisons[k+'_reprise']=register(data[k].mean(0),copies[k].mean(0),region,1.5,160,0)
    for a,b in [('A','C'),('A','B'),('C','B')]:
        comparisons[a+'_'+b]=register(data[a].mean(0),data[b].mean(0),region,1,0,0)
    fits={}
    for box in P['bands']:
        tests={}
        for m in ['dark','absolute','gradient']:
            matches=traces(data['B'].mean(0),box,m)
            tests[m]=dict(candidates=matches,first=geometry(box,matches[0]))
        fits[box['name']]=tests
    return dict(source_sha256=sha(META),screens=info,receipts=receipts,central_texture_crop_xy=region,
      registered_comparisons=comparisons,bands=fits,
      limits=['The strongest local straight line is a descriptive choice in each box. The hand covers part of B.',
        'A geometric angle requires a calibrated spatial image. The zero-offset alternative assumes a homogeneous speed, plane reflector, line in the dip direction and matching display speed. Both here assume one horizontal unit per tick. Neither is an inversion of this display.',
        'The azimuth and endpoints of an actual structure are undetermined. Re-edited film is not another data collection.'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frames',type=Path)
    p.add_argument('--verify',type=Path)
    a=p.parse_args()
    if a.verify:
        report=json.loads(a.verify.read_bytes())
        assert sha(META)==report['source_sha256']
        for k,spec in P['frames'].items():
            _,v=world(spec)
            for key in v:
                if v[key] is not None:np.testing.assert_allclose(v[key],report['screens'][k][key],atol=1e-9)
        for box in P['bands']:
            for case in report['bands'][box['name']].values():
                g=geometry(box,case['candidates'][0])
                for n,val in g.items():
                    if val is not None:np.testing.assert_allclose(val,case['first'][n],atol=1e-9)
        print('Display transforms and conditional geometry reproduced.')
    else:print(json.dumps(run(a.frames),allow_nan=False,indent=1))

