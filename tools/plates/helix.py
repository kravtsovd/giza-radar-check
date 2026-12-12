"""Compare the inked spiral with the duplicate detail before annotation. See helix_plan.json."""
from pathlib import Path
from argparse import ArgumentParser
import json,hashlib
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_gradient_magnitude,map_coordinates,binary_dilation
from scipy.optimize import minimize

here=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan_path=here/'helix_plan.json'
plan=json.loads(plan_path.read_bytes())

def pearson(a,b):
    x,y=a-a.mean(),b-b.mean()
    return float(np.sum(x*y)/np.sqrt(np.sum(x*x)*np.sum(y*y)))

def align(im):
    # analysis A held-out lower half is meaningful only when it never contributes to the fitted transform.
    x0,y0,x1,y1=plan['rect_overlay']
    crop=im[y0:y1,x0:x1]
    v=im[:,:,0]-im[:,:,2]
    field=v[y0:y1,x0:x1]
    peak=crop.max(axis=2)
    ok=~binary_dilation(peak<=65,structure=np.ones((7,7)))
    h,w=ok.shape
    y,x=np.indices(ok.shape,dtype=float)
    up=y<h//2
    def sample(p,ix):
        dx,dy,ex,ey=p
        return map_coordinates(v,[y0+y[ix]+dy+(y[ix]-(h-1)/2)*ey/100,
                                  x0+x[ix]-391+dx+(x[ix]-(w-1)/2)*ex/100],order=1)
    train=ok&up
    def loss(p):
        return 1-pearson(sample(p,train),field[train])
    opt=minimize(loss,np.zeros(4),bounds=[(-12,12),(-12,12),(-4,4),(-4,4)],method='Powell',options=dict(ftol=1e-9,xtol=1e-6))
    a=sample(opt.x,np.s_[:,:])
    def read(b):
        k=ok&b
        r=dict(n=int(k.sum()),r=pearson(a[k],field[k]))
        for axis,l in enumerate(['dy','dx']):
            k2=np.diff(k.astype(int),axis=axis)==0
            k2&=k.take(np.arange(k.shape[axis]-1),axis=axis)
            r[l]=pearson(np.diff(a,axis=axis)[k2],np.diff(field,axis=axis)[k2])
        return r
    out=dict(optimizer_ok=bool(opt.success),initial_dx=-391,extra_dx_dy_scale_pct=opt.x.tolist(),upper=read(up),held_lower=read(~up))
    b=out['held_lower']
    out['registered']=bool(opt.success and b['r']>=.90 and min(b['dy'],b['dx'])>=.70)
    return a,peak,out

def shift(field,mask):
    a=field-field.mean(0)
    b=mask.astype(float)
    spec=np.fft.rfft(a,axis=0)*np.fft.rfft(b,axis=0).conj()
    scores=np.fft.irfft(spec.sum(1),n=len(b))/b.sum()
    assert np.isclose(scores[0],a[mask].mean())
    assert np.isclose(scores[1],a[np.roll(mask,1,axis=0)].mean())
    rank=1+int(np.sum(scores[1:]>=scores[0]))
    return dict(n=int(b.sum()),signal=float(scores[0]),shift_max=float(scores[1:].max()),rank=rank,
        count=len(b),best_shift=int(np.argmax(scores)),positive_top5=bool(scores[0]>0 and rank<=.05*len(b)))

def pitch(a,extra=None):
    n,p=a.shape
    h=n//2
    z=a.astype(float)-np.repeat([a[:h].mean(0),a[h:].mean(0)],h,axis=0)
    steps=np.arange(120,601)/10
    e=np.exp(-2j*np.pi/steps[:,None]*np.arange(h))
    energies=np.sum(np.abs(np.einsum('ij,jk->ik',e,z[:h]))**2,axis=1)
    best=int(np.argmax(energies))
    def measure(s):
        # analysis Preserve both phase and amplitude, including the phase advance to the next half.
        theta=np.arange(n)*2*np.pi/s
        X=np.stack((np.sin(theta),np.cos(theta)),axis=1)
        X[:h]-=X[:h].mean(0)
        X[h:]-=X[h:].mean(0)
        coef=np.linalg.lstsq(X[:h],z[:h],rcond=None)[0]
        fitted=np.einsum('ij,jk->ik',X,coef)
        def gain(k):
            return float(1-np.sum((fitted[k]-z[k])**2)/np.sum(z[k]**2))
        return dict(step_px=float(s),train=gain(slice(h)),held=gain(slice(h,None)))
    r=measure(steps[best])
    r.update(dict(ncols=p,energy_sum=float(energies[best]),candidates=len(steps)))
    if extra is not None:r['at_trace_period']=measure(extra)
    return r

def compare(a,peak,threshold):
    m=peak<=threshold
    edges=gaussian_gradient_magnitude(a,2)
    out={}
    for name,field in [('red_minus_blue',a),('edges',edges)]:
        r={}
        for name2,s in [('full',slice(None)),('upper',slice(len(m)//2)),('lower',slice(len(m)//2,None))]:
            r[name2]=shift(field[s],m[s])
        r['passes']=all(v['positive_top5'] for v in r.values())
        out[name]=r
    cols=np.any(m,axis=0)
    out['trace']=pitch(m[:,cols])
    out['unmarked']=pitch(a[:,cols],out['trace']['step_px'])
    return out

def main():
    arg=ArgumentParser()
    arg.add_argument('--image',type=Path,required=True)
    arg.add_argument('--out',type=Path,required=True)
    args=arg.parse_args()
    if sha(args.image)!=plan['sha256']:raise ValueError('Source image differs')
    a,peak,registration=align(np.asarray(Image.open(args.image).convert('RGB'),dtype=float))
    result=dict(source=plan['sources'][0],plan=sha(plan_path),source_sha256=plan['sha256'],registration=registration,
                family='Two properties. Three regions must agree per property. Two alternate black thresholds. Ranks include the original alignment. No probability model.',
                thresholds={})
    if registration['registered']:
        for t in (65,35,95):result['thresholds'][t]=compare(a,peak,t)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(sha(args.out),registration)

if __name__=='__main__':main()


