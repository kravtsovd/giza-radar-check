"""Compare an oblique video display to the open panel of published Figure 28.

The figure and video were seen before this retrospective fit. A region excluded
from the numerical optimization is not an independent experiment.
https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7663061092
"""
import argparse
import hashlib
import json
from pathlib import Path

import fitz
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter,map_coordinates
from scipy.optimize import least_squares

OUT=Path(__file__).with_suffix('.json')
PAPER='https://mdpi-res.com/d_attachment/remotesensing/remotesensing-14-05231/article_deploy/remotesensing-14-05231.pdf?version=1666593872#page=25'
FRAME='https://youtu.be/YVr8nkbian8?t=3960'
PAPER_SHA='29d7be57ed9522e916ca347724f1f427e74a63a8eb349d8016dd384e7977c79d'
PIXELS='82211767b6d18fb26f1516f143e43cb6826afad6e52e9d8a1657c2126fb7d5e0'


def get28(pdf):
    assert hashlib.sha256(pdf.read_bytes()).hexdigest()==PAPER_SHA
    with fitz.open(pdf) as doc:
        assert any(t[0]==219 for t in doc[24].get_images())
        pic=fitz.Pixmap(doc,219)
        data=pic.samples
    assert hashlib.sha256(data).hexdigest()==PIXELS
    return np.frombuffer(data,np.uint8).reshape(652,1384,3)


def mapped(p,x,y):
    u=(x-390)/100
    v=(y-250)/170
    m=1+p[6]*u+p[7]*v
    return p[0]+(p[2]*u+p[4]*v)/m,p[1]+(p[3]*v+p[5]*u)/m


def design(img,p,x,y,dx=0,dy=0):
    a,b=mapped(p,x,y)
    rgb=np.stack([map_coordinates(ch,[b+dy,a+dx],mode='nearest',order=1) for ch in img],axis=1)
    r,g,b=rgb.T
    return np.c_[np.ones(len(x)),r,g,b,r*g,r*b,g*b,r*r,g*g,b*b]


def color_fit(M,z):
    lhs=np.einsum('ni,nj->ij',M,M)+1.e-3*np.eye(M.shape[1])
    rhs=np.einsum('ni,nj->ij',M,z)
    return np.linalg.solve(lhs,rhs)


def multiply(m,c):
    return np.einsum('ij,jk->ik',m,c)


def corr(A,B):
    u=A-A.mean(axis=0)
    v=B-B.mean(axis=0)
    return round(float((u*v).sum()/np.sqrt((u*u).sum()*(v*v).sum())),7)


def score(A,B):
    return dict(r=corr(A,B),channels=[corr(a,b) for a,b in zip(A.T,B.T)],
                rmse=round(float(255*np.sqrt(((A-B)**2).mean())),5),n=len(A))


def fit(pic,cam):
    # coordinates refer to the unobscured panel origin. The projector records only part of it.
    panel=pic[21:581,930:1372].astype(float)/255
    img=gaussian_filter(panel,(3.,3.,0.)).transpose(2,0,1)
    y,x=np.mgrid[86:415:3,310:481:3]
    use=((y<193)|(y>360))&((x>=336)|(y<382))
    x=x[use]
    y=y[use]
    z=cam[y,x]
    def residual(t):
        M=design(img,t,x,y)
        return (multiply(M,color_fit(M,z))-z).ravel()
    # Use manually inspected shape and tilt for the initial guess.
    p0=[260,272,175,265,6,-2,0.,0.]
    bounds=([222,252,140,245,-10,-12,-.04,-.04],[295,295,209,290,22,12,.04,.04])
    reg=least_squares(residual,p0,bounds=bounds,x_scale='jac',max_nfev=60,ftol=1e-9)
    assert reg.success
    p=reg.x
    V=design(img,p,x,y)
    M=color_fit(V,z)
    train=score(z,multiply(V,M))
    bounds_xy=mapped(p,x,y)
    inside=(bounds_xy[0]>=0)&(bounds_xy[0]<441)&(bounds_xy[1]>=0)&(bounds_xy[1]<559)
    train['source_inside']=int(inside.sum())
    def test(xa,xb,ya,yb):
        y,x=np.mgrid[ya:yb:2,xa:xb:2]
        x=x.ravel()
        y=y.ravel()
        a,b=mapped(p,x,y)
        def compare(dx,dy):
            def values(x,y):
                return multiply(design(img,p,x,y,dx,dy),M)
            q=values(x,y)
            z=cam[y,x]
            h=cam[y+4,x]-cam[y-4,x]
            k=values(x,y+4)-values(x,y-4)
            j=cam[y,x+4]-cam[y,x-4]
            l=values(x+4,y)-values(x-4,y)
            return dict(dx=dx,dy=dy,rgb=score(z,q),vertical_change=score(h,k),horizontal_change=score(j,l))
        offsets=[i for i in range(-50,51,5) if i]
        allc=[compare(0,i) for i in offsets]+[compare(i,0) for i in offsets]
        peak=compare(0,0)
        return dict(camera_box=[xa,xb,ya,yb],mapped_box=np.round([a.min(),a.max(),b.min(),b.max()],3).tolist(),
                    center=peak,offsets=allc,better={key:sum(f[key]['r']>peak[key]['r'] for f in allc) for key in ['rgb','vertical_change','horizontal_change']})
    return dict(params=p.round(8).tolist(),colors=M.round(8).tolist(),fit=train,
                holdout=test(328,453,202,351),middle=test(346,426,212,345))


def run(pdf,frame):
    pic=get28(pdf)
    rgb=np.array(Image.open(frame).convert('RGB'))
    assert rgb.shape==(480,854,3)
    sha=hashlib.sha256(rgb.tobytes()).hexdigest()
    return dict(video=FRAME,frame_sha256=sha,pdf=PAPER,pdf_sha256=PAPER_SHA,figure_rgb_sha256=PIXELS,
        fit=fit(pic,rgb.astype(float)/255),
        setup=['The image was visually inspected. Fit source coordinates and a quadratic RGB map on video rows 86 through 192 or 361 through 414. See the exact three-pixel sampling in the script.',
               'The fitted color transfer uses a single set of coefficients in the entire image. An 8-pixel two-sided difference tests fine structure.',
               'RGB correlations remove the channel means. Camera bounds exclude the last pixel. Shifts move the source in native Figure 28b pixels.',
               'Registration measures visual reuse. It cannot verify capture dates or infer the radar source. The two boxes overlap. The middle is a subset.'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frame',required=True,type=Path)
    p.add_argument('--pdf',required=True,type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--inspect',action='store_true')
    a=p.parse_args()
    result=run(a.pdf,a.frame)
    if a.check:
        previous=json.loads(OUT.read_text())
        assert result['frame_sha256']==previous['frame_sha256']
        for k in ('middle','holdout'):
            for t in ('rgb','vertical_change','horizontal_change'):
                np.testing.assert_allclose(result['fit'][k]['center'][t]['r'],previous['fit'][k]['center'][t]['r'],atol=1e-4)
    elif not a.inspect:
        with OUT.open('x') as f:f.write(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    v=result['fit']
    print(v['params'],v['fit'])
    for k in ('holdout','middle'):
        print(k,v[k]['mapped_box'],[v[k]['center'][t]['r'] for t in ['rgb','vertical_change','horizontal_change']],v[k]['better'])

