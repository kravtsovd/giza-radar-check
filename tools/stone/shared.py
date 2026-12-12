"""Measure similar shapes in plotted H/V spectra. No inference of source identity from these figures."""
import argparse
import itertools
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
from field import HERE,sha,line,fitz,io,Image

FREQ=np.geomspace(.1,10.,512)
SLICES=[(FREQ>=.4)&(FREQ<3.2),(FREQ>=3.2)&(FREQ<=9.)]


def fingerprint(img,a,delta):
    # ignore captions and box boundaries. The red curve may overlap either directional curve.
    l,r=a['x']
    region=img[:,l:r+1]
    s=a['axis']
    qs={}
    for channel,cut in [('all','any'),('red',12),('green',10),('blue',10)]:
        raw=region if channel in ['all','red'] else np.roll(region,-(1 if channel=='green' else 2),axis=-1)
        xx,hz,z,has,d=line(raw,s,cut)
        x=(np.log10(FREQ)+1)*.5*xx[-1]+delta
        values=np.interp(x,xx,z)
        smooth=gaussian_filter1d(values,11)
        quality=np.interp(x,xx,d)<=3
        qs[channel]=dict(value=values,fine=values-smooth,ok=quality)
    return qs


def sim(a,b,s):
    def corr(x,y):
        x=x-np.mean(x);y=y-np.mean(y)
        return float(np.sum(x*y)/np.sqrt(np.sum(x*x)*np.sum(y*y)))
    out={}
    for k,x in a.items():
        y=b[k]
        ok=s & x['ok'] & y['ok']
        coverage=float(ok.sum()/s.sum())
        if coverage<.5:
            out[k]=[None,None,None,round(coverage,4)]
            continue
        fine=corr(x['fine'][ok],y['fine'][ok])
        v=x['value'][ok];w=y['value'][ok]
        diff=float(np.sqrt(np.mean((v-w)**2)))
        out[k]=[round(fine,6),round(diff,6),round(corr(v,w),6),round(coverage,4)]
    return out


def same(z):
    def valid(s):
        return (s['all'][0] or 0.)>.95 and s['all'][1]<.03 and (s['red'][0] or 0.)>.9
    return all(valid(s) for s in z)


def run(f):
    inputs={}
    for entry in (HERE/'shared-plan.sha256').read_text().strip().splitlines():
        code,key=entry.split()
        assert sha((HERE/key).read_bytes())==code
        inputs[key]=code
    plan=json.loads((HERE/'field-plan.json').read_bytes())
    events=json.loads((HERE/'field.json').read_bytes())['stations']
    raw=f.read_bytes()
    assert sha(raw)==plan['sha256']
    pdf=fitz.open(stream=raw,filetype='pdf')
    imgs={int(k):np.array(Image.open(io.BytesIO(pdf.extract_image(v)['image'])).convert('RGB')) for k,v in plan['xrefs'].items()}
    curves=[{dx:fingerprint(imgs[r['figure']],r,dx) for dx in [0,-1,1]} for r in events]
    pairs=[]
    for i,j in itertools.combinations(range(37),2):
        a=events[i]['mp']
        b=events[j]['mp']
        def check(dx):return [sim(curves[i][0],curves[j][dx],scope) for scope in SLICES]
        z=check(0)
        passes=same(z)
        quality=min(v['all'][0] or -1 for v in z)
        pairs.append(dict(pair=[a,b],same_figure=events[i]['figure']==events[j]['figure'],below_above_3p2=z,
            min_fine=quality,threshold=passes,shift_checks=[same(check(k)) for k in [-1,1]]))
    assert len(pairs)==666
    pairs.sort(key=lambda p:-p['min_fine'])
    for fig in range(5,12):
        peers=[p for p in pairs if p['same_figure'] and events[p['pair'][0]-1]['figure']==fig]
        for rank,r in enumerate(peers,1):r['within_figure_rank']=rank
    high=[p['pair'] for p in pairs if p['threshold']]
    robust=[p['pair'] for p in pairs if p['threshold'] and all(p['shift_checks'])]
    print('threshold',high,'stable',robust,'top',[(a['pair'],a['min_fine']) for a in pairs[:8]])
    return dict(pins=inputs,script=sha(Path(__file__).read_bytes()),source=plan['doi'],
        scale='0.1 to 10 Hz, 512 equal log steps. Remove a Gaussian with sigma 11 bins from log10 H/V. The two windows are 0.4-3.2 Hz and 3.2-9 Hz. Use only X samples within three columns of color in each trace.',
        columns=['fine structure correlation','RMS log10 difference','full profile correlation','coverage'],
        threshold_pairs=high,both_nudges=robust,notes='Green and blue are secondary when visible. Rounded values used. A repeated shape cannot establish a repeated record. No count is an effective sample size.',pairs=pairs)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pdf',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    args.out.write_text(json.dumps(run(args.pdf),indent=1,allow_nan=False)+'\n')

