"""Independently read Fig. 6 and check the arithmetic of Tables 1 and 3.
Input: the open article PDF from protocol.json. Requires Poppler, NumPy, SciPy and Pillow.
"""
from pathlib import Path
from hashlib import sha256
import argparse
import json
from itertools import product
import math
import subprocess
import tempfile

import numpy as np
from scipy.ndimage import maximum_filter
from PIL import Image

HERE=Path(__file__).resolve().parent


def verified(file,digest):
    raw=file.read_bytes()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError('Changed source '+file.name)
    return raw


def extract(path,p):
    verified(path,p['sha256'])
    cfg=p['figure6']
    n=str(cfg['pdf_page'])
    with tempfile.TemporaryDirectory() as td:
        stem=Path(td)/'profile'
        subprocess.run(['pdfimages','-f',n,'-l',n,'-png',str(path),str(stem)],check=True)
        with Image.open(stem.with_name('profile-000.png')) as im:
            image=np.array(im.convert('RGB'))
    if list(image.shape[:2][::-1])!=cfg['size'] or sha256(image.tobytes()).hexdigest()!=cfg['rgb_sha256']:
        raise ValueError('Unexpected decoded figure')
    return image


def observe(grey,accepted,corridor,origin,stop,profile=False):
    # colored annotations can cross a return and create a second line.
    first,last=corridor
    records=np.arange(origin-8,stop+9)
    keep=accepted[records,first:last]
    pixels=grey[records,first:last]
    rows=np.array([float(np.median(g[w])) if any(w) else np.nan for w,g in zip(keep,pixels)])
    blank=np.where(~np.isfinite(rows))[0]
    if blank.size:
        if blank[0]==0 or blank[-1]==len(rows)-1 or any(np.diff(blank)==1):
            return dict(gap=records[blank].tolist())
        rows[blank]=(rows[blank-1]+rows[blank+1])/2
    demeaned=rows-np.convolve(rows,np.full(13,1/13.),mode='same')
    energy=np.sqrt(np.convolve(demeaned**2,np.full(7,1/7.),mode='same'))
    z=(records-origin)*(3.5/(stop-origin))
    def peak(a,b):
        sel=np.where((z>=a)&(z<=b))[0]
        i=sel[energy[sel].argmax()]
        if i<9 or i>=len(z)-9:raise ValueError('Convolution edge')
        return dict(y=int(records[i]),depth_m=float(z[i]),contrast=float(energy[i]),retained=int(keep[i].sum()))
    p=peak(.3,1.7)
    q=peak(1.7,3.4)
    a,b=p['depth_m'],q['depth_m']
    out=dict(primary=p,secondary=q,double_error_m=b-2*a,
             first_error_m=a-1.34,second_error_m=b-2*1.34,
             passed=bool(abs(a-1.34)<=.07 and abs(b-2*a)<=.14),
             interpolated=records[blank].tolist())
    if profile:
        inside=(z>=.3)&(z<=3.4)
        out['profile']={'y':records[inside].tolist(),'rms':energy[inside].round(6).tolist(),
                        'n':keep[inside].sum(axis=1).tolist()}
    return out


def scan(rgb,p):
    channels=rgb.astype(float)
    grey=channels.mean(axis=2)
    chroma=np.ptp(channels,axis=2)
    out={}
    for label,(a,b) in p['axis_pixels_at_0_and_3_5_m'].items():
        data={}
        for name,(lo,hi) in p['regions'].items():
            def get(rail=2,cut=20,dx=0,dy=0,start=lo,stop=hi,**kw):
                valid=maximum_filter(chroma>cut,size=1+2*rail)==0
                return observe(grey,valid,(start,stop),a+dx,b+dy,**kw)
            result=dict(primary=get(profile=True),
                        eight_axis_shifts={f'{dx},{dy}':get(dx=dx,dy=dy) for dx,dy in product((-1,0,1),repeat=2) if (dx or dy)},
                        mask_checks={f'{rail},{cut}':get(rail,cut) for rail,cut in [(2,10),(2,35),(1,20),(3,20)]},
                        parts=[get(start=pos,stop=pos+45) for pos in range(lo,hi,45)])
            data[name]=result
        out[label]=data
    return out


def velocities(p):
    centers,sd,n=np.asarray(p['rows'],float).T
    count=int(sum(n))
    center=float(np.average(centers,weights=n))
    between=sum(n*(centers-center)**2)
    variants={}
    for ddof,den in product([0,1],repeat=2):
        pooled=math.sqrt((between+sum((n-ddof)*sd**2))/(count-den))
        # Bound the norm change of the centered means and within-group spreads by the norm of rounding perturbations.
        rad=.5*math.sqrt((sum(n)+sum(n-ddof))/(count-den))
        variants[f'group_ddof_{ddof}_total_ddof_{den}']=dict(sd_m_s=pooled,integer_rounding_bound_m_s=rad)
    return dict(n=count,equal_group_mean=float(centers.mean()),block_weighted_m_s=center,
                block_weighted_rounding_interval_m_s=[center-.5,center+.5],pooled=variants)


def scale(p):
    c=p['adopted_m_s']
    f=p['figure6']['center_hz']
    mon=p['figure6']['one_way_depth_m']
    a=np.array([k for v in p['wall_depths_m'].values() for k in v if k is not None])
    def check(frac):
        return dict(fraction=frac,n=len(a),above_70mm=int((a*frac>.07000000001).sum()),
                    monolith_mm=1000*mon*frac,maximum_mm=float(1000*max(a)*frac))
    return dict(implied_two_way_microseconds=1e6*2*mon/c,nominal_wavelength_m=c/f,
           one_sd=check(p['stated_spread_m_s']/c),
           comparisons=[check(v) for v in p['requested_relative_checks']],
           north_upper_discrepancies=[dict(name='NW'+str(8+i),figure_m=v,table_m=w) for i,(v,w) in
             enumerate(zip(p['north_upper_figure9c_m'],p['north_upper_table3_m'],strict=True)) if v!=w],
           note='Same travel time and a relative speed change. This is a scale sensitivity, not the total measurement error. The two tables describe different tasks.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    lock=(HERE/'protocol.sha256').read_text().split()[0]
    p=json.loads(verified(HERE/'protocol.json',lock))
    raw=extract(args.pdf,p)
    result=dict(protocol=lock,speed=velocities(p),calibration=scale(p),observations=scan(raw,p['figure6']))
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['speed'],result['calibration'])
    for a,reg in result['observations'].items():
        for name,x in reg.items():
            r=x['primary']
            extra=list(x['eight_axis_shifts'].values())+list(x['mask_checks'].values())
            print(a,name,[(key,round(r[key]['depth_m'],4),round(r[key]['contrast'],3)) for key in ['primary','secondary']],
                   round(r['double_error_m'],4),r['passed'],sum(t.get('passed',False) for t in extra),'of',len(extra),
                   [t.get('passed') for t in x['parts']])
    print(sha256(args.out.read_bytes()).hexdigest())


if __name__=='__main__':main()
