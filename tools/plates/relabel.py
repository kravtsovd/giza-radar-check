"""Transfer the display coordinates of three labeled panels by texture agreement. See relabel_plan.json."""
from pathlib import Path
from itertools import product
from argparse import ArgumentParser
import json,hashlib
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter,map_coordinates
from scipy.optimize import minimize
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan=json.loads((HERE/'relabel_plan.json').read_bytes())
marks=json.loads((HERE/'relabel_points.json').read_bytes())
links={**plan['sources'],'extra':marks['extra']}
def read(v,path):
    f=links[v]
    if sha(path)!=f['sha256']:raise ValueError(v+' differs from the measured source')
    a=Image.open(path).convert('RGB')
    if 'frame' in f:assert list(a.size)==f['frame']
    return np.array(a,dtype=float)

def norm(a,b):
    a=a.ravel()-a.mean()
    b=b.ravel()-b.mean()
    return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()))

def maps(im,rect):
    x,y,u,v=rect
    crop=im[y:v,x:u]
    field=(crop[:,:,0]-crop[:,:,2])/255.
    short=gaussian_filter(field,(.003*len(field),.003*field.shape[1]))
    long=gaussian_filter(field,(.022*len(field),.022*field.shape[1]))
    return field,short-long

def at(im,transform,x,y):
    a,b,c,d=transform
    return map_coordinates(im,[((y-.5)*b+.5+d)*(im.shape[0]-1),((x-.5)*a+.5+c)*(im.shape[1]-1)],order=1,mode='nearest')

def controls(a,b):
    result={'flip_x':norm(a,b[:,::-1]),'flip_y':norm(a,b[::-1]),'flip_xy':norm(a,b[::-1,::-1])}
    for i in [0,1]:
        for step in [-5,-4,-3,-2,-1,1,2,3,4,5]:
            result[f'axis{i}_{step}']=norm(a,np.roll(b,round(a.shape[i]*step/10),axis=i))
    return result

def fit(x,y):
    m,k=np.polyfit(np.array(x,float),np.array(y,float),1)
    return dict(slope=m,offset=k,max_error=max(abs(m*np.array(x)+k-y)))

def similarity(m,p,limits):
    y,x=np.mgrid[limits[0]:limits[1]:144j,.04:.96:168j]
    init=[1.,1.,0.,0.]
    base=[at(z,init,x,y) for z in m]
    def compare(h):
        field,texture=[at(z,h,x,y) for z in p]
        return dict(pearson=norm(base[0],field),rank=spearmanr(base[0].ravel(),field.ravel()).statistic,
            texture=norm(base[1],texture),controls=controls(base[1],texture))
    def loss(h):return -norm(base[1],at(p[1],h,x,y))
    return compare,loss

def carry(g,j,affine):
    # the raster-to-raster fit has a direction, so invert it before transporting vertical labels.
    _,b,_,d=affine
    m=plan['metric'];p=plan['pixels'][j]
    ticks=plan['ticks_y_px']
    ylaw=fit(ticks[0],ticks[j+1])
    q=ylaw['slope'];k=ylaw['offset']
    def original(yp):
        return (((yp-p[1])/(p[3]-p[1]-1)-d-.5)/b+.5)*(m[3]-m[1]-1)+m[1]
    def values(ystart,ysix):
        def z(y):return (original(y)-ystart)*600/(ysix-ystart)
        z0=z(k)
        per=z(k+q)-z0
        box=[z(y)for y in marks['white_y'][j]]
        return dict(m_per_label_px=per,z0_m=z0,heights_as_depths_m=[z(y)for y in ticks[j+1]],white_top_bottom_m=box,
                    white_mid_m=float(np.mean(box)),indices={str(h):(h-z0)/per for h in [600.,648.,785.]},
                    bottom_m=z(p[3]-1),label_per_100m=100/per)
    y0,ym=[v[1] for v in plan['ticks_y_m']]
    c=values(y0,ym);alt=values(m[1],ym)
    sweep=[values(y0+h,ym+v) for h,v in product((-6.,6.),repeat=2)]
    g.update(tick_fit=ylaw,text_centers=c,top_zero=alt,
        independent_six_screen_px_ranges={k:[min(v[k] for v in sweep),max(v[k] for v in sweep)] for k in ['m_per_label_px','z0_m','white_mid_m','bottom_m']})

def register(master,other,j):
    p=maps(other,plan['pixels'][j])
    check,loss=similarity(master,p,(.04,.48))
    later,_=similarity(master,p,(.52,.96))
    init=[1.,1.,0.,0.]
    res=minimize(loss,init,method='Powell',bounds=[(.94,1.06),(.94,1.06),(-.04,.04),(-.04,.04)],options={'xtol':1e-5,'ftol':1e-7})
    assert res.success
    after=later(res.x)
    comp=max(after['controls'].values())
    passed=after['texture']>.35 and after['texture']>comp
    g=dict(channel=['horizontal','vertical','oblique'][j],normal_upper=check(init),normal_lower=later(init),
        mapped_upper=check(res.x),mapped_lower=after,affine=res.x,strongest_control=comp,pass_display_transfer=bool(passed))
    carry(g,j,res.x)
    return g

def segment(j,s):
    f=lambda key,n:fit(s[key],np.arange(len(s[key]))*marks['tick_step']+s[n])
    az=f('x','az_start');rg=f('y','range_start')
    ends=[]
    for end in s['ends']:
        if end is None:
            ends.append(None)
        else:
            a,r=end
            ends.append([az['offset']+a*az['slope'],rg['offset']+r*rg['slope']])
    delta=(np.array(ends[1])-ends[0]) if ends[0] is not None else None
    return dict(source=s['input'],az_tick_fit=az,range_tick_fit=rg,estimates_az_range=ends,delta=delta,
              xy_length=float(np.linalg.norm(delta)) if delta is not None else None,
              endpoint_tolerance=[s['span']*az['slope'],s['span']*rg['slope']])

def unpack(a):
    if isinstance(a,np.ndarray):return a.tolist()
    if isinstance(a,np.generic):return a.item()
    raise TypeError(type(a))
def run(args):
    master=maps(read('talk',args.talk),plan['metric'])
    other=read('later',args.later)
    read('extra',args.extra)
    read('overview',args.overview)
    groups=[register(master,other,j)for j in range(3)]
    data=dict(plan=sha(HERE/'relabel_plan.json'),marks=sha(HERE/'relabel_points.json'),code=sha(Path(__file__)),sources=links,
        ordering='Fit upper part only. Evaluate lower part with parameters fixed. The controls transform only the lower part.',
        channels=groups,green_lines=[segment(j,s) for j,s in enumerate(marks['lines'])],
        scope='An inferred linear display transformation, conditional on similar features being the same plotted samples. These are selected secondary readings. Only channels that pass the texture test qualify. The white rectangle need not mark a structure. No phase array, pixel spacing on the ground, survey datum or independent metric measurement is supplied by this transfer.')
    for g in groups:print(g['channel'],g['normal_lower']['texture'],g['mapped_lower']['texture'],g['strongest_control'],g['pass_display_transfer'],g['text_centers']['m_per_label_px'],g['text_centers']['white_mid_m'])
    args.out.write_text(json.dumps(data,indent=2,allow_nan=False,default=unpack)+'\n')
    print(sha(args.out))

if __name__=='__main__':
    ap=ArgumentParser()
    for n in ['talk','later','extra','overview','out']:ap.add_argument('--'+n,type=Path,required=True)
    run(ap.parse_args())

