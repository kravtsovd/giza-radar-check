"""A comparison of two Osiris figures. See levels_plan.json.
Usage: levels.py --directory <images> --may <May frame> --rings <rings.json>.
Use publisher images only under their own terms. No image is shipped.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.optimize import minimize, linear_sum_assignment
from scipy.signal import find_peaks
from scipy.stats import spearmanr
from matplotlib.colors import rgb_to_hsv

HERE=Path(__file__).resolve().parent
PLAN=HERE/'levels_plan.json'
E=json.loads((HERE/'extension_plan.json').read_text())
ER=json.loads((HERE/'extension_results.json').read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def proxy(rgb):
    # Display order only. Dark blue through cyan, green, yellow, brown.
    c=rgb_to_hsv(rgb/255.)
    h=(c[:,:,0]*6.+1.)%6.-1.
    return np.clip(4.-h,0.,5.)

def red_share(rgb):
    return 5.*rgb[:,:,0]/(rgb.sum(2)+12.)

def corr(x,y):
    return np.corrcoef(x.ravel(),y.ravel())[0,1]

def warp(data,other,init,clip=None):
    # Coordinates are those of the master. Train above the horizontal midline.
    # The masks omit the box and ink in the top of the composite.
    def samples(bottom=False,step=5):
        y,x=np.mgrid[25:data.shape[0]-25:step,30:data.shape[1]-30:step]
        s,t,u,v=init
        keep=((y>677) if bottom else (y<677))&(u*y+v>=18)&(u*y+v<other.shape[0]-18)
        if clip and not bottom:keep&=clip(x,y)
        return y[keep],x[keep]
    y,x=samples()
    filt=lambda a,s:nd.gaussian_filter(a,sigma=s)
    def get(arr,y,x,params):
        s,t,u,v=params
        return nd.map_coordinates(arr,(u*y+v,s*x+t),order=1,mode='nearest')
    offset=np.array([.012,6.,.012,6.])
    answer=np.zeros(4)
    for width in [7.,2.]:
        a=filt(data,width)[y,x]
        b=filt(other,width*.5*(init[0]+init[2]))
        obj=lambda k:1.-corr(a,get(b,y,x,init+offset*k))
        fit=minimize(obj,answer,method='Powell',bounds=[(-4,4)]*4,options={'xtol':1.e-5,'ftol':1.e-8})
        answer=fit.x
    pars=init+offset*answer
    checks=[]
    for bot in [False,True]:
        y,x=samples(bot,3)
        a=data[y,x]
        b=get(other,y,x,pars)
        mask=np.isfinite(a)&np.isfinite(b)
        shifts=[]
        for move in [-20,20]:
            for dim in [0,1]:
                shifts.append(corr(a,get(other,y+move*dim,x+move*(1-dim),pars)))
        checks.append(dict(n=len(a),pearson=corr(a,b),spearman=spearmanr(a[mask],b[mask]).statistic,
            shifts20=shifts,best_shift=max(shifts)))
    return dict(map_master_to_other=pars,upper=checks[0],lower=checks[1])

def registration(d,may):
    path=lambda name:d/name
    get=lambda f:np.array(Image.open(f).convert('RGB'),float)
    master=get(path('arf-khafre-master.jpeg'))
    a=proxy(master)
    plan=[('figure6',path('mei-january-2026-fig6.jpg'),[.59,421.,.533,4.],None),
          ('march',path('malanga-march-2025-panel.png'),[.454,0,.410,-82.],lambda x,y:(x<115)|(x>405)),
          ('may',may,[.985,6.,.905,-184.],lambda x,y:(x<100)|(x>623)|((x>408)&(x<595)&
               (np.minimum.reduce([abs(y-q) for q in [296,405,435,542,671]])>19)))]
    out={}
    for name,file,init,clip in plan:
        img=get(file)
        if name=='may':
            assert list(Image.open(file).size)==E['screen']
            l,t,r,b=E['crop']
            img=img[t:b,l:r]
        out[name]=dict(sha=sha(file),**warp(a,proxy(img),np.array(init),clip))
    inverted=path('arf-khafre-inversion.jpg')
    rgb=255-get(inverted)
    out['inversion']=dict(sha=sha(inverted),corr=corr(rgb,master),
                          rms_rgb=np.sqrt(np.mean((rgb-master)**2)))
    return master,out

def match(peaks,labels,tol,cycle=False):
    err=np.abs(labels[:,None]-peaks[None,:])
    if cycle:err=np.minimum(err,60-err)
    cost=np.c_[err,10.*np.ones((len(labels),len(labels)))]
    r,j=linear_sum_assignment(cost)
    delta=cost[r,j]
    assert len(delta)==len(labels)
    return dict(targets=labels,peaks=peaks,assigned=[peaks[v] if v<len(peaks) else None for v in j],
          absolute_error_capped=delta,loss=delta.mean(),inside=delta<=tol,n_inside=int((delta<=tol).sum()),
          n_unmatched=int(sum(j>=len(peaks))),n_unused=int(len(peaks)-sum(j<len(peaks))))

def extract(peakslope,profile,prom=.20,sigma=7,spacing=40):
    z=np.polyval(peakslope,np.arange(len(profile)))
    y=nd.gaussian_filter1d(profile,sigma)
    ind,props=find_peaks(y,distance=spacing,prominence=prom)
    keep=(z[ind]>-5)&(z[ind]<105)
    i=ind[keep]
    return dict(y=i,z=z[i],prominence=props['prominences'][keep],
                proxy=y[i],curve=np.interp(np.arange(0,100.01,.5),z,y))

def views(rgb,reg,rings):
    a=proxy(rgb)
    _,_,sy,by=reg['may']['map_master_to_other']
    master_y=(np.asarray(ER['measured']['centers_y'])-by)/sy
    target_y=(ER['measured']['target_y']-by)/sy
    labels=np.array([u['z'] for u in rings])
    tol=np.array([u['rz'] for u in rings])
    ruler=np.polyfit(master_y,labels[:3],1)
    physical=np.polyfit(master_y,ER['fixed']['anchors_mid_m'],1)
    signal=lambda x,w,m: m[:,x-w//2:x+w//2+1].mean(1)
    def line(x=450,w=101,m=a,prom=.20,sigma=7):
        res=extract(ruler,signal(x,w,m),prom,sigma)
        lower=res['z'][(res['z']>=40)&(res['z']<100)]
        return dict(profile=res,score=match(lower,labels[3:],tol[3:]))
    main=line()
    control=[]
    for i in range(50,a.shape[1]-50):
        if i==450:continue
        k=line(i)['score']
        control.append([i,k['loss'],k['n_inside']])
    def summary(c,m):
        u=np.array(c)
        return dict(n=len(u),loss_as_low=int(np.sum(u[:,1]<=m['loss']+1.e-9)),
            hits_as_high=int(np.sum(u[:,2]>=m['n_inside'])),
            median=np.median(u[:,1:],axis=0),best_loss=c[u[:,1].argmin()],best_count=c[u[:,2].argmax()])
    shifts=[]
    for offset in np.arange(0,60,.5):
        shifted=(labels[3:]-40+offset)%60+40
        k=match(main['score']['peaks'],shifted,tol[3:],True)
        if offset==0:base=k
        else:shifts.append([offset,k['loss'],k['n_inside']])
    other={}
    for name,opts in [('narrow',dict(w=51)),('wide',dict(w=151)),('left',dict(x=420)),('right',dict(x=480)),
            ('low',dict(prom=.1)),('high',dict(prom=.35)),('red_fraction',dict(m=red_share(rgb))),
            ('smooth',dict(sigma=15)),('subtract',dict(m=a-np.median(a,axis=1)[:,None]))]:
        other[name]=line(**opts)['score']
    step=np.polyfit(np.arange(1,4),labels[:3],1)
    regular=np.polyval(step,np.arange(4,10))
    f=main['profile']
    return dict(labels=labels,radii=tol,master_y=master_y,target_y=target_y,fit=ruler,
        fits_above=np.polyval(ruler,master_y),arrow_on_second_plot_m=np.polyval(ruler,target_y),
        arrow_on_ground_m=np.polyval(physical,target_y),physical_at_peaks_m=np.polyval(physical,f['y']),
        master_y_at_marks=(labels-ruler[1])/ruler[0],main=main,
        columns=summary(control,main['score']),column_scores=control,cyclic=summary(shifts,base),
        cyclic_baseline=base,cyclic_scores=shifts,sensitivity=other,
        regular_predicted=regular,regular_err_against_marks=regular-labels[3:],
        regular_in_marks=int((abs(regular-labels[3:])<=tol[3:]).sum()),
        regular_vs_peaks=match(main['score']['peaks'],regular,tol[3:]))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--may',type=Path,required=True)
    p.add_argument('--rings',type=Path,required=True)
    p.add_argument('--out',type=Path,default=HERE/'levels_results.json')
    x=p.parse_args()
    master,reg=registration(x.directory,x.may)
    rings=json.loads(x.rings.read_text())['rings']
    data=views(master,reg,rings)
    print('map')
    for name,v in reg.items():
        if 'upper' in v:print(name,v['map_master_to_other'],v['upper']['pearson'],v['lower']['pearson'],v['lower']['best_shift'])
    print(data['master_y'],data['fit'],data['arrow_on_second_plot_m'],data['arrow_on_ground_m'])
    print(data['main']['profile']['z'],data['main']['score'])
    print(data['columns'],data['cyclic'])
    print([(name,v['n_inside']) for name,v in data['sensitivity'].items()])
    out=dict(plan_sha=sha(PLAN),master_sha=sha(x.directory/'arf-khafre-master.jpeg'),sources=reg,comparison=data)
    x.out.write_text(json.dumps(out,default=lambda a:a.tolist(),allow_nan=False,indent=1)+'\n')
if __name__=='__main__':main()
