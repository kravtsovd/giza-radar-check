"""Recover plotting choices from the original embedded Khufu graphics.

See khufu_plan.json for the prior, coordinates, dependencies and limitations.
All calculations refer to the paper's displayed values. They cannot provide
a transfer function for the sensor or the medium.
"""
from pathlib import Path
import json
from itertools import product
import hashlib
import argparse
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.stats import rankdata
import pymupdf as pdf

HERE=Path(__file__).resolve().parent
INFO=json.loads((HERE/'pdf_results.json').read_text())['journal']
PLAN=json.loads((HERE/'khufu_plan.json').read_text())
CONTROL=[52,18]

def digest(p):
    with p.open('rb') as h:
        return hashlib.file_digest(h,'sha256').hexdigest()

def panels(file):
    if digest(file)!=INFO['sha256']:raise ValueError('Different journal file')
    out={}
    with pdf.open(file) as doc:
        for i in range(23,28):
            item=INFO['figures'][i-1]
            r=pdf.Pixmap(doc,item['xref'])
            assert r.n==3 and hashlib.sha256(r.samples_mv).hexdigest()==item['pixels']
            out[i]=np.frombuffer(r.samples,dtype='uint8').reshape(r.height,r.width,3)
    return out

def clipped(raw,bounds):
    x,y,x1,y1=bounds
    return raw[y:y1+1,x:x1+1]

def decode(img,src,bar,lookup=None):
    x,y,y1=bar
    key=np.median(src[y:y1+1,x-4:x+5],axis=1)
    # Match to unique colors so a plateau in the bar uses the middle row.
    unique,inv=np.unique(key,axis=0,return_inverse=True)
    inv=inv.ravel()
    value=1-np.bincount(inv,weights=np.linspace(0,1,len(inv)))/np.bincount(inv)
    distance,index=(lookup(unique,img) if lookup is not None else cKDTree(unique).query(img.reshape(-1,3),workers=1))
    return value[index].reshape(img.shape[:2]),distance.reshape(img.shape[:2])

def valid_mask(i,err):
    valid=err<60
    if i==24:
        for x,y,x1,y1 in PLAN['drawn_boxes']:
            for k in [x,x1]:valid[y-9:y1+10,k-9:k+10]=False
            for k in [y,y1]:valid[k-9:k+10,x-9:x1+10]=False
        for x,y in [(359,295),(401,531),(377,685)]:
            valid[y-38:y+39,x-24:x+25]=False
    if i==27:
        valid[:155,:143]=False
        valid[210:430,290:720]=False
        valid[403:642,118:470]=False
    for k in (slice(0,10),slice(-10,None)):
        valid[:,k]=False
        valid[k,:]=False
    return valid

def corr(a,b):
    x,y=a-np.mean(a),b-np.mean(b)
    return float(np.sum(x*y)/np.sqrt(np.sum(x*x)*np.sum(y*y)))

def summary(a,b):
    return dict(pearson=corr(a,b),spearman=corr(rankdata(a),rankdata(b)))

def lags(a,mask,d,n):
    # Zero padding removes circular pairs. Each valid pair enters once.
    v=a[:,d:]-a[:,:-d]
    valid=mask[:,d:]&mask[:,:-d]
    for k in range(1,d):
        valid &= mask[:,k:k+v.shape[1]]
    v=(v-v[valid].mean())*valid
    def cross(x,y):
        ft=np.fft.rfft(x,n=2*v.shape[1],axis=1)
        fy=ft if x is y else np.fft.rfft(y,n=2*v.shape[1],axis=1)
        c=(fy*ft.conj()).sum(0)
        return np.fft.irfft(c,n=2*v.shape[1])
    dots=cross(v,v)
    sums=cross(valid,v*v)
    j=np.arange(1,n+1)
    result=dots[j]/np.sqrt(sums[j]*sums[-j])
    for dt in (18,52):
        if dt>n:continue
        legal=valid[:,dt:] & valid[:,:-dt]
        x=v[:,dt:][legal]
        y=v[:,:-dt][legal]
        direct=np.sum(x*y)/np.sqrt(np.sum(x*x)*np.sum(y*y))
        assert abs(result[dt-1]-direct)<1e-10
    return result

def minimum(curve,lo,hi):
    i=lo+np.argmin(curve[lo-1:hi])
    return dict(lag=int(i),corr=float(curve[i-1]))

def scan(a,valid,delta,extended=False):
    result=[]
    for vec,m,lag in ((a,valid,52),(a.T,valid.T,18)):
        curve=lags(vec,m,delta,min(240,vec.shape[1]//2) if extended else 95)
        stat=minimum(curve,8,95)
        nearby=np.r_[lag-6:lag-2,lag+3:lag+7]
        stat.update(at_prior=float(curve[lag-1]),neighbor_median=float(np.median(curve[nearby-1])),
                    near_prior=minimum(curve,lag-3,lag+3),curve=curve.tolist())
        if extended:
            stat['extended']=minimum(curve,8,len(curve))
        result.append(stat)
    return result

def footprint(i,m,d,img):
    ok=valid_mask(i,d)
    rows=dict(frac_used=float(np.mean(ok)),rgb_error_p50_p95=np.percentile(d,[50,95]).tolist())
    rb=img[:,:,0].astype(float)-img[:,:,2].astype(float)
    for name,field in [('bar',m),('red_blue',rb)]:
        rows[name]={str(j):scan(field,ok,j,extended=i>24 and j==3) for j in (1,3,5)}
    if i==24:
        rows['quadrants']=[]
        for top,left in product((0,1),repeat=2):
            z=np.s_[450*top:450*(top+1),504*left:504*(left+1)]
            rows['quadrants'].append([minimum(np.asarray(c['curve']),8,95) for c in scan(m[z],ok[z],3)])
    return rows

def colors(file):
    images=panels(file)
    fields={}
    report={}
    for i in range(24,28):
        img=clipped(images[i],PLAN['rectangles'][str(i)])
        field,err=decode(img,images[24],PLAN['bar'])
        fields[i]=(field,valid_mask(i,err))
        stat=footprint(i,field,err,img)
        other,_=decode(img,images[24],PLAN['bar2'])
        mask=fields[i][1]
        stat.update(second_bar_corr=corr(field[mask],other[mask]),
                    second_bar_median_difference=float(np.median(abs(field[mask]-other[mask]))))
        report[str(i)]=stat
        print(i,'d1,d3,d5',[(round(c['corr'],3),c['lag']) for s in stat['bar'].values() for c in s],flush=True)
    return images,fields,report

def zoom(fields,i,slack=55):
    master,ma=fields[24]
    detail,ok=fields[i]
    h,w=detail.shape
    y,x=np.indices((h,w))
    initial=np.asarray(PLAN['drawn_boxes'][i-25],float)
    yn,xn=y/(h-1.),x/(w-1.)
    # Only alternating strips train the alignment. No chamber region is scored here.
    train=(y//40)%2==0
    subset=ok & train & (y%5==0)&(x%5==0)
    val=ok & ~train & (y%3==0)&(x%3==0)
    def warp(params,ax,ay):
        x0,y0,x1,y1=params[:4]
        return np.array([y0+(y1-y0)*ay,x0+(x1-x0)*ax])
    def interp(a,z,order=1):
        return ndi.map_coordinates(a,z,order=order,mode='nearest')
    ax,ay=xn[subset],yn[subset]
    sel=detail[subset]
    # Fill annotations using nearby valid pixels in the coarse optimization only.
    indices=ndi.distance_transform_edt(~ma,return_distances=False,return_indices=True)
    filled=master[tuple(indices)]
    params=np.r_[initial,1.,0.]
    trials=[]
    for scale in [6.,2.,.65]:
        base=ndi.gaussian_filter(filled,scale)
        def residual(p):
            q=warp(p,ax,ay)
            return p[4]*interp(base,q)+p[5]-sel
        fit=least_squares(residual,params,
            bounds=(np.r_[initial-slack,.4,-.25],np.r_[initial+slack,1.75,.25]),
            loss='soft_l1',f_scale=.035,max_nfev=60)
        params=fit.x
        trials.append(dict(smoothing_grid_px=scale,box=params[:4].tolist(),gain=float(params[4]),
                           constant=float(params[5]),converged=bool(fit.success)))
    def test(box,flipx=False,flipy=False):
        q=warp(box,1-xn[val] if flipx else xn[val],1-yn[val] if flipy else yn[val])
        idx=(interp(ma.astype(float),q)>.99)&(q[0]>=0)&(q[0]<master.shape[0]-1)&(q[1]>=0)&(q[1]<master.shape[1]-1)
        a,b=interp(master,q)[idx],detail[val][idx]
        return dict(n=len(a),rmse=float(np.mean((a-b)**2)**.5),**summary(a,b))
    scales=(np.array([w-1,h-1])/(params[2:4]-params[:2]))
    shifts=[dict(dx=dx,dy=dy,**test(params[:4]+[dx,dy,dx,dy])) for dx,dy in product([-48,0,48],repeat=2) if dx or dy]
    return dict(source_fig=i,box_declared=initial.tolist(),stages=trials,slack=int(slack),
        touches_boundary=bool(np.any(abs(params[:4]-initial)>=slack-.1)),
        scale_horizontal_vertical=scales.tolist(),unfitted=test(initial),held_back_rows=test(params),
        mirrored=[test(params,True,False),test(params,False,True)],translated=shifts,
        earlier_lags_in_detail_grid=(scales*CONTROL).tolist())

def read_trace(im,points,wid,displacement,selector,split,reverse,size):
    # Ignore the yellow line and all boxes on the right. The remaining echo band is gray.
    vec=np.asarray(points,float)
    lengths=np.linalg.norm(np.diff(vec,axis=0),axis=1)
    apex=.5 if split=='equal' else lengths[0]/lengths.sum()
    alpha=np.linspace(0,1,size)
    k=(1.-alpha) if reverse else alpha
    j=(k>apex).astype(int)
    fraction=np.where(j==1,(k-apex)/(1-apex),k/apex)
    xy=vec[j]+fraction[:,None]*(vec[j+1]-vec[j])
    scale=(vec[j+1]-vec[j])/lengths[j,None]
    normal=scale[:,::-1]*np.array([-1,1])
    path=xy[:,None,:]+normal[:,None,:]*(displacement+np.arange(-wid,wid+1))[None,:,None]
    ix=np.rint(path).astype(int)
    rgb=im[ix[:,:,1],ix[:,:,0]].astype(float)
    gray=rgb.mean(axis=2)
    gray[np.ptp(rgb,axis=2)>25]=np.nan
    if displacement==0:
        gray[:,wid-3:wid+4]=np.nan
    values=np.nanmedian(gray,axis=1) if selector=='median' else np.nanmean(gray,axis=1)
    valid=np.isfinite(values)
    return np.interp(alpha,alpha[valid],values[valid]),int(np.sum(~valid)),(1-apex if reverse else apex)

def detrend(x,y):
    k=np.arange(len(x))
    def remove(v):return v-np.polyval(np.polyfit(k,v,1),k)
    return corr(remove(x),remove(y))

def echo(images,fields):
    m,ok=fields[24]
    field=np.where(ok,m,np.nan)
    keep=np.any(ok,axis=0)
    col,sd=np.full(field.shape[1],np.nan),np.full(field.shape[1],np.nan)
    col[keep]=np.nanmean(field[:,keep],axis=0)
    sd[keep]=np.nanstd(field[:,keep],axis=0)
    def compare(split,width,s,rev,displacement=0):
        x,n,apex=read_trace(images[23],PLAN['line23'],width,displacement,s,split,rev,len(col))
        def one(t):
            use=keep & t
            a,b=x[use],col[use]
            return dict(**summary(a,b),detrended=detrend(a,b),sd_corr=corr(a,sd[use]))
        left=np.linspace(0,1,len(col))<=apex
        return dict(split=split,halfwidth=width,selector=s,reversed_to_match_north=rev,displacement=displacement,
                    no_read_columns=n,all=one(keep),first=one(left),second=one(~left))
    tests=[compare(split,width,s,rev) for split,width,s,rev in
           product(['equal','distance'],[12,20,30],['median','mean'],[True,False])]
    displaced=[compare('equal',20,'median',True,d) for d in np.r_[-120:-35:10,40:121:10].tolist()]
    assert np.sum(keep)>m.shape[1]*.9
    return dict(primary=compare('equal',20,'median',True),other_settings=tests,displaced=displaced,
                columns_valid=int(np.sum(keep)),columns=len(keep))

def area(images,fields):
    vals,mask=fields[24]
    overlay=clipped(images[24],PLAN['left_overlay']).astype(float)
    h,w=vals.shape
    ny,nx=overlay.shape[:2]
    gy,gx=np.indices(vals.shape)
    # Test the approximate full-frame mapping in a red-minus-blue residual.
    b=clipped(images[24],PLAN['rectangles']['24']).astype(float)
    def high(a):
        z=a[:,:,0]-a[:,:,2]
        return ndi.gaussian_filter(z,3.)-ndi.gaussian_filter(z,18.)
    x=high(overlay)
    y=high(b)
    v=mask & (gy%6==0) & (gx%6==0)
    u=(gy[v]*(ny-1)/(h-1),gx[v]*(nx-1)/(w-1))
    samples=[]
    for dy,dx in product(range(-24,25,2),repeat=2):
        mapped=ndi.map_coordinates(x,[u[0]+dy,u[1]+dx],order=1,mode='nearest')
        samples.append([corr(y[v],mapped),dx,dy])
    best=max(samples)
    fieldsums={}
    for label in ['ideal_vertices','visible_vertices']:
        verts=PLAN['pyramid'][label]
        def measures(dx,dy):
            px=gx*(nx-1)/(w-1)+dx+PLAN['left_overlay'][0]
            py=gy*(ny-1)/(h-1)+dy+PLAN['left_overlay'][1]
            roof=np.interp(px,*np.asarray(verts).T)
            part={}
            for k,z in [('above',py<roof),('inside',(py>=roof)&(py<verts[0][1])),('below',py>=verts[0][1])]:
                a=vals[z&mask]
                part[k]=dict(share=float(z.mean()),valid=int(a.size),mean=float(a.mean()),median=float(np.median(a)))
            return part
        fieldsums[label]=dict(full=measures(0,0),translated=measures(*best[1:]))
    ruler=np.linalg.norm(np.diff(np.asarray(PLAN['ruler']['endpoints']),axis=0))
    scale=[(nx-1)/(w-1)*50/ruler,(ny-1)/(h-1)*50/ruler]
    alt=[(nx-1)/(w-1)*230.3/(1290-15),(ny-1)/(h-1)*146.6/(865-60)]
    return dict(scale_from_ruler_m_per_px=scale,alternative_scale_m_per_px=alt,
      reference_dimensions='https://gizamedia.rc.fas.harvard.edu/documents/barta_caj_15-2_2005.pdf#page=7',
      shift_check=dict(dx_dy_overlay_px=best[1:],best=best[0],unmoved=[v for v,dx,dy in samples if dx==dy==0][0]),
      area=fieldsums)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--journal',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    h=(HERE/'khufu_plan.sha256').read_text().split()[0]
    if digest(HERE/'khufu_plan.json')!=h:raise ValueError('Plan hash changed')
    images,fields,maps=colors(args.journal)
    crops={}
    for i in (25,26,27):
        z=zoom(fields,i)
        crops[i]=z
        print(i,'zoom',z['held_back_rows']['pearson'],z['scale_horizontal_vertical'],flush=True)
    expanded={i:zoom(fields,i,110) for i in (25,26,27)}
    comp=area(images,fields)
    print('overlay',comp['shift_check'],flush=True)
    tr=echo(images,fields)
    print('intensity',tr['primary'],flush=True)
    ans=dict(protocol_sha256=h,pdf_sha256=INFO['sha256'],source=PLAN['source'],maps=maps,zoom=crops,
      alignment=comp,echo=tr,expanded_exploratory=expanded,
      sensitivity_note="The first fit touched at least one boundary per close-up. The expanded search was added afterwards.",
      limits=['The comparison concerns printed color levels only. No input tomographic volume was available.',
        'Correlation describes these pixels. Neighboring pixels are dependent.',
        'Looking for a negative derivative lag does not identify a unique smoothing filter.',
        'The echo comparison is from the separately scaled panels. The V shape provides no pixel-level correspondence.'])
    args.out.write_text(json.dumps(ans,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main()
