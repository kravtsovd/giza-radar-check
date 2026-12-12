"""Compare coordinates and colour channels on published Giza slides. See display_pair_plan.json.
Supply the five frames by name. The hashes and video times fix this particular measurement.
Only images that clear all the alignment checks are eligible for a scale comparison.
"""
from argparse import ArgumentParser
from pathlib import Path
from itertools import permutations,product
import json
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize,isotonic_regression
from scipy.spatial import cKDTree
from relabel import norm,at,similarity,sha,unpack,fit

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'display_pair_plan.json'
PLAN=json.loads(SOURCE.read_bytes())
assert sha(SOURCE)=='aa12abd0322e71ce30920d1bfcb2836ed6cabeda566ecbcb455c37a4f3a36cb6'
HVO='HVO'
IDENTITY=[1.,1.,0.,0.]
LABELS=[0.,650.,1200.]
def load(args):
    result={}
    for name,src in PLAN['sources'].items():
        f=getattr(args,name)
        if sha(f)!=src['sha256']:raise ValueError(name+' source changed')
        im=Image.open(f)
        assert list(im.size)==src['frame']
        result[name]=np.asarray(im.convert('RGB'),float)
    return result
def crop(im,b):
    x,y,r,s=b
    return im[y:s,x:r]
def textures(a):
    return a,gaussian_filter(a,np.array(a.shape)*.003)-gaussian_filter(a,np.array(a.shape)*.022)
def palette(im,rect,bar):
    # learn each colour ramp from its own print. Quantization and clipping preclude a unique inverse.
    x,y,u,v,r1,z1,r2,z2=bar
    track=np.median(crop(im,[x,y,u,v]),axis=1)
    lookup=cKDTree(track[2:-2])
    pix=crop(im,rect)
    gap,index=lookup.query(pix,k=1)
    row=index+2
    field=z1+(row+y-r1)*(z2-z1)/(r2-r1)
    inner=gap[15:-15,15:-15]
    qual=dict(rgb_distance_p50_p90_p99=np.percentile(inner,[50,90,99]),display_range=[field.min(),field.max()],
              within_five_rows_low_end=float((row[15:-15,15:-15]>=len(track)-6).mean()))
    return textures(field),qual
def maps(images,site):
    p=PLAN[site]
    a=crop(images[p['rgb']],p['composite'])/255
    out={'rgb':textures(a.mean(2)),'raw':a}
    checks={}
    for j,name in enumerate(['H','V','O','color']):
        im=images[p['hvo' if j<3 else 'color']]
        rect=p['channel'][j] if j<3 else p['rendered']
        out[name],checks[name]=palette(im,rect,p['bars'][j])
    return out,checks
def align(source,target):
    first,loss=similarity(source,target,(.04,.48))
    test,_=similarity(source,target,(.52,.96))
    res=minimize(loss,IDENTITY,method='Powell',bounds=[(.94,1.06),(.94,1.06),(-.04,.04),(-.04,.04)],options={'xtol':1e-5,'ftol':1e-7})
    if not res.success:raise RuntimeError(res.message)
    later=test(res.x)
    return dict(upper=first(res.x)['texture'],lower=later,initial_lower=test(IDENTITY)['texture'],affine=res.x)
def match(main,other):
    results={}
    for x,dests in [('rgb',HVO),('color',list(HVO)+['rgb'])]:
        for y in dests:
            r=align(main[x],main[y])
            control=align(main[x],other[y])
            t=r['lower']['texture']
            beat=max(r['lower']['controls'].values())
            r.update(opposite=control['lower']['texture'],opposite_fit=control['affine'],strongest=beat,
                     passes=bool(t>.35 and t>beat and t>control['lower']['texture']))
            results[x+'_'+y]=r
    return results

def linear(scale,translate):
    return lambda x:np.asarray(x)*scale+translate
def direction(affine):
    return [affine[1],affine[3]+.5-.5*affine[1]]
def convert(y,box):
    return (np.asarray(y,float)-box[1])/(box[3]-box[1]-1)
def screen(y,box):
    return np.asarray(y)*(box[3]-box[1]-1)+box[1]
def one_path(p,records,ch):
    # RGB to HVO and colour to HVO meet on the same indexed panel. Do not apply either fit backwards.
    if ch=='direct':
        r=records['color_rgb']
        c,d=direction(r['affine'])
        a,b=1.,0.
        passed=r['passes']
    else:
        r,s=[records[src+'_'+ch] for src in ['rgb','color']]
        a,b=direction(r['affine'])
        c,d=direction(s['affine'])
        passed=r['passes'] and s['passes']
    tr=linear(a/c,(b-d)/c)
    back=linear(c/a,(d-b)/a)
    m,pix=p['composite'],p['rendered']
    def project(y):return screen(tr(convert(y,m)),pix)
    def original(y):return screen(back(convert(y,pix)),m)
    y0,ym,yf=p['ticks']['rgb']
    u0,ut=p['ticks']['rendered']
    def calc(h,k):
        return linear(600/(k-h),-600*h/(k-h))
    def branch(h,r):
        z=calc(h,ut)
        v=project([r,ym,yf])
        factor=(pix[3]-pix[1]-1)*.02
        sweeps={}
        for pert in [0,factor]:
            vals=[]
            for i,j,t,e in product([-6.,6.],[-6.,6.],[-6.,6.],[-pert,pert]):
                zz=calc(h+i,ut+j)
                vals.append(zz(project(ym+t)+e))
            sweeps['plus_2pct' if pert else 'labels_only']=[min(vals),max(vals)]
        col=np.array([550.,600.,648.,650.,1000.])
        rgb=original(h+(ut-h)*col/600)
        return dict(rgb_labels_as_color_m=z(v),at650_sensitivity_m=sweeps,
                color_m=col,as_rgb_screen_y=rgb,as_rgb_m_piecewise=np.where(rgb<=ym,(rgb-r)*650/(ym-r),650+(rgb-ym)*550/(yf-ym)),
                as_rgb_m_linear=(rgb-r)*1200/(yf-r),
                rgb_648_via_left_segment_as_color_m=z(project(r+(ym-r)*648/650)),
                rgb_648_via_endpoints_as_color_m=z(project(r+(yf-r)*648/1200)))
    data=dict(eligible=passed,from_rgb_normalized_to_color=[a/c,(b-d)/c],
              image_y_for_rgb_ticks=project([y0,ym,yf]),centers=branch(u0,y0),top_zero=branch(pix[1],m[1]))
    if ch!='direct':
        k=HVO.index(ch)
        box=p['channel'][k]
        rows=p['ticks']['hvo'][k]
        line=fit(np.arange(1,len(rows)+1)*p['ticks']['step'],rows)
        index=lambda h:(screen(h,box)-line['offset'])/line['slope']
        rgb=lambda y:index(linear(a,b)(convert(y,m)))
        tone=lambda y:index(linear(c,d)(convert(y,pix)))
        data.update(index_axis=line,from_rgb_0_650_1200=rgb([y0,ym,yf]),from_color_0_600=tone([u0,ut]),
            rendered_m_per_index=600/(tone(ut)-tone(u0)),rgb_m_per_index=1200/(rgb(yf)-rgb(y0)),
            rgb_648_index_adjacent=rgb(y0+(ym-y0)*648/650),rgb_648_index_endpoints=rgb(y0+(yf-y0)*648/1200),
            rendered_648_index=tone(u0+(ut-u0)*648/600))
    return data
def routes(p,records):
    rr={ch:one_path(p,records,ch) for ch in list(HVO)+['direct']}
    good=[k for k,v in rr.items() if v['eligible']]
    tests={}
    for name in ['labels_only','plus_2pct']:
        vals=[v for k in good for h in ['centers','top_zero'] for v in rr[k][h]['at650_sensitivity_m'][name]]
        tests[name]=dict(envelope=[min(vals),max(vals)] if vals else None,
                robust_discrepancy=bool(len(set(good)&set(HVO))>=2 and (min(vals)>650 or max(vals)<650)))
    t0,tm,tf=p['ticks']['rgb']
    return dict(rgb_mid_by_endpoints_m=(tm-t0)*1200/(tf-t0),routes=rr,valid=good,criterion=tests)
def monotone(x,y,xval):
    bins,idx,n=np.unique(np.round(x,4),return_inverse=True,return_counts=True)
    by=np.bincount(idx.ravel(),weights=y)/n
    curve=isotonic_regression(by,weights=n)
    return np.interp(xval,bins,curve.x)
def colors(v,r):
    def sample(lo,hi):
        y,x=np.mgrid[lo:hi:144j,.04:.96:168j]
        field=np.column_stack([at(v[name][0],r['rgb_'+name]['affine'],x,y).ravel()for name in HVO])
        target=np.column_stack([at(v['raw'][:,:,i],IDENTITY,x,y).ravel()for i in range(3)])
        return field,target
    a,b=sample(.04,.48)
    u,vv=sample(.52,.96)
    def evaluate(z):
        color=lambda p:p-p.mean(1)[:,None]
        e=z-vv
        return dict(rmse=np.sqrt((e**2).mean()),mean_abs=np.abs(e).mean(),by_rgb=[norm(z[:,i],vv[:,i])for i in range(3)],
                intensity_corr=norm(z.mean(1),vv.mean(1)),chromatic_corr=norm(color(z),color(vv))if np.std(color(z))>1e-10 else None,
                chromatic_rmse=np.sqrt((color(e)**2).mean()))
    p=np.linalg.lstsq(np.c_[np.ones(len(a)),a],b,rcond=None)[0]
    exact=np.einsum('ij,jk->ik',np.c_[np.ones(len(u)),u],p)
    mean=np.column_stack([monotone(a.mean(1),b[:,j],u.mean(1))for j in range(3)])
    def fitset(c):
        return np.column_stack([monotone(a[:,i],b[:,j],u[:,i])for j,i in enumerate(c)])
    perm={''.join(HVO[i]for i in c):evaluate(fitset(c))for c in permutations(range(3))}
    return dict(eligible=all(r['rgb_'+key]['passes']for key in HVO),train_pairwise=np.corrcoef(a.T),test_pairwise=np.corrcoef(u.T),
                linear_unclipped=p,linear=evaluate(exact),clip_linear=evaluate(exact.clip(0,1)),common=evaluate(mean),
                permutation_key='letters are the sources for R, G, B in that order',permutations=perm,
                test_achromatic_floor=float(np.sqrt(((vv-vv.mean(1)[:,None])**2).mean())))
def main(args):
    photos=load(args)
    one,two='Khafre','Menkaure'
    p={site:maps(photos,site)for site in [one,two]}
    out=dict(sha256=sha(SOURCE),alignment_library=sha(HERE/'relabel.py'),program=sha(Path(__file__)),sites={},
             scope='Fitted upper textures and transported display labels. Pictures were selected before formal comparison. Actual depth, polarization measurements, co-registration to surveyed locations and subsurface interpretation are outside this test.')
    for name,control in [(one,two),(two,one)]:
        z,checks=p[name]
        corr=match(z,p[control][0])
        g=dict(palette=checks,links=corr,depth=routes(PLAN[name],corr),channels=colors(z,corr))
        out['sites'][name]=g
        print(name,g['depth']['valid'],g['depth']['criterion'],flush=True)
    args.out.write_text(json.dumps(out,default=unpack,allow_nan=False,indent=1)+'\n')
    print(sha(args.out))
if __name__=='__main__':
    ap=ArgumentParser()
    for n in [*PLAN['sources'],'out']:ap.add_argument('--'+n,type=Path,required=True)
    main(ap.parse_args())

