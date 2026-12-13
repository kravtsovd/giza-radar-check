"""Transfer the same two survey cuts to Figure 28 in the 2022 paper.

https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7663061092
The two plots in the figure use the same section with different overlays.
No radar array values are inferred from the color index.
"""
import argparse
import json
from pathlib import Path
import itertools

import numpy as np
from matplotlib import colormaps
from scipy.ndimage import gaussian_filter,gaussian_filter1d
from scipy.spatial import cKDTree

import zed_projector as camera
import zed_test as z

OUT=Path(__file__).with_suffix('.json')
PROFILE=OUT.with_name('zed_paper_profiles.json')
FIRST=dict(floor=527,ceiling=406,ridge=79,left=446,right=554)
DXY=(683,9)


def vertical_alignment(fig):
    # use the panel borders for horizontal placement. Check vertical registration in separate strips.
    blurred=gaussian_filter(fig.astype(float),(2,2,0))
    entries=[]
    for x0,x1 in ((260,345),(350,410),(446,555),(610,682),(254,684)):
        y,x=np.mgrid[28:545:2,x0:x1]
        target=blurred[y,x].reshape(-1,3)
        scores=[camera.corr(target,blurred[y+i,x+DXY[0]].reshape(-1,3)) for i in range(0,19)]
        entries.append(dict(x_start=x0,x_stop=x1,dy=int(np.argmax(scores)),scores=scores))
    return entries


def obtain(pdf):
    pic=camera.get28(pdf)
    x0,x1=FIRST['left']+DXY[0],FIRST['right']+DXY[0]
    y0,y1=24,572
    raw=pic[y0:y1,x0:x1+1]
    dist,indices=cKDTree(colormaps['jet'](np.linspace(0,1,256))[:,:3]*255).query(raw,workers=1)
    widths=[]
    for portion in [.6,.4,.8,1.]:
        mid=(x0+x1)//2
        half=round(portion*(x1-x0)/2)
        lo,hi=mid-half,mid+half+1
        val=indices[:,lo-x0:hi-x0]
        widths.append(dict(fraction=portion,x0=lo,x_stop=hi,sums=val.sum(axis=1).tolist()))
    return dict(paper=camera.PAPER,pdf_sha256=camera.PAPER_SHA,rgb_sha256=camera.PIXELS,section=FIRST,offset=DXY,
                measurements='Use the first panel for coordinates and the unoverlaid field in the second for colors. The vertical panel shift is also checked with strip correlations.',
                palette='Nearest of 256 samples from jet in RGB. Integer rows and columns, index zero at top left of full raster, stop excluded.',
                distances_median_90=np.percentile(dist,[50,90]).round(5).tolist(),
                y0=y0,y_stop=y1,strips=widths,correlations_dy_0_to_18=vertical_alignment(pic))


def read(p,axis,s,bands,f,c,dy):
    pp=(f-c)/z.HEIGHT
    k=s*pp/z.ruler()['pixels_per_m']
    sig=gaussian_filter1d(p,k)
    hits=z.extrema(sig,axis)
    details={}
    for name,geometry in bands.items():
        b=f+dy-geometry[:,:,::-1]*pp
        details[name]=dict(count=z.membership(b,hits,0.,False),margin=z.membership(b,hits,0.10*pp,False),
                           reversed=z.membership(b,hits,0.,True),rows=b.round(3).tolist())
    keep=(f+dy-22.5*pp,f+dy-5.*pp)
    return dict(sigma_pixels=k,sigma_m=k/pp,display_sigma=s,offset=dy,floor=f,ceiling=c,
                mm_per_pixel=1000/pp,ridge_height=(f-FIRST['ridge'])/pp,
                cut=details,extrema=[a[(a>keep[0])&(a<keep[1])].tolist() for a in hits])


def compute():
    data=json.loads(PROFILE.read_text())
    a=json.loads(OUT.with_name('zed_test.json').read_text())
    bands={k:np.array(a['cuts'][k]['bands_m']) for k in ['east','west','historical']}
    y=np.arange(data['y0'],data['y_stop'])
    rows=[]
    f,c=FIRST['floor'],FIRST['ceiling']
    for entry in data['strips']:
        u=np.array(entry['sums'])*100/255/(entry['x_stop']-entry['x0'])
        tests=[read(u,y,s,bands,f,c,DXY[1]) for s in z.SCALES]
        rows.append(dict(fraction=entry['fraction'],x0=entry['x0'],x_stop=entry['x_stop'],by_sigma=tests))
        if entry['fraction']==.6:
            motion=[]
            for df,dc,dy in itertools.product([-2,0,2],[-2,0,2],[-1,0,1]):
                test=read(u,y,6,bands,f+df,c+dc,DXY[1]+dy)
                motion.append([df,dc,dy,test['ridge_height'],[test['cut'][k]['count']['counts'] for k in ('east','west')]])
    heights=[(1921.6-1692.8)*.0254,(1923.7-1692.8)*.0254]
    def limits(f,c):
        return [dict(df=i,dc=j,height=h,predicted_y=f+i-(f+i-c-j)/h*z.ruler()['reference_m'])
                for i,j,h in itertools.product([-2,0,2],[-2,0,2],heights)]
    return dict(plan='https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7663061092',source=data['paper'],
            profile_sha256=z.digest(PROFILE),survey_sha256=a['survey_sha256'],fig28=rows,
            sensitivity_floor_ceiling_panels=motion,
            ridge_bounds=dict(turin=limits(z.FLOOR,z.CEILING),paper=limits(f,c)),
            reading=['Each row counts the five courses of stone and five voids in order from the bottom.',
                     'The first strip is the center 60 percent of the visible room. Compare equivalent physical smoothing across displays.',
                     'The sensitivity table uses floor error, ceiling error, panel registration error, ridge in metres and counts in both cuts.',
                     'The ridge ranges combine the measured ceiling range and changes in the drawing picks. They are deterministic envelopes.'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pdf',type=Path)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    if a.pdf:
        raw=obtain(a.pdf)
        if a.check:assert json.loads(PROFILE.read_text())==json.loads(json.dumps(raw))
        else:
            with PROFILE.open('x') as f:f.write(json.dumps(raw,separators=(',',':'))+'\n')
        print('best vertical shifts',[r['dy'] for r in raw['correlations_dy_0_to_18']])
    obj=compute()
    if a.check:assert json.loads(OUT.read_text())==obj
    else:
        with OUT.open('x') as f:f.write(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')
    for strip in obj['fig28']:
        a=strip['by_sigma'][0]
        print(strip['fraction'],[a['cut'][k]['count']['counts'] for k in ('east','west')],a['extrema'])
    print(z.digest(OUT))
