"""A conditional reconstruction of printed pitches, then a separate screen test.

P. Camelia, tables 1-2, sec. 4.2-4.4, 5.2, 6.1, 9.1.3 and Appendices A and B.
https://www.academia.edu/167376646/Boundary_induced_phase_locking_and_guided_helical_modes_in_SAR_Doppler_tomography_of_the_Giza_Plateau
Design and prior information: https://github.com/kravtsovd/giza-radar-check/issues/23
Run: python pitch_grid.py /path/to/full-8848.png --out pitch_grid.json
The frame origin, bounds and SHA256 are in display_pair_plan.json.
Use --arithmetic in place of the frame to reproduce the table audit alone.
"""
from argparse import ArgumentParser
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json

H=F(1200)
A=F(1,20)
VALUES={'1':{'1C-4c':'66.9','8C-4a':'60.2','8C-4b':'52.3'},
        '2':{'HH':'46.2','OBL':'66.8','VV':'85.9'}}

# solve both inequalities exactly. A lower bound on the bin period becomes an upper bound on row count.
def allowed(p):
    for k in range(1,int(2*H/(p-A))+1):
        lo,hi=(p-A)*k,(p+A)*k
        if hi<=H:continue
        smallest=max(2*k,2+H//(hi-H))
        largest=1+H//(lo-H) if lo>H else None
        if largest is None or smallest<=largest:
            yield (k,smallest,largest,lo,hi)

def solutions(table):
    choices=[list(allowed(F(p))) for p in table.values()]
    for group in product(*choices):
        k,left,right,low,high=zip(*group)
        a=max(left)
        b=min((x for x in right if x is not None),default=None)
        if b is not None and a>b:continue
        yield dict(bins=dict(zip(table,k)),first=a,last=b,span_half_open_m=[float(max(low)),float(min(high))])

def reconstruct():
    out={}
    for key,table in VALUES.items():
        sol=list(solutions(table))
        assert len(sol)==1
        bins=sol[0]['bins']
        sample=320 if key=='1' else 512
        records={}
        for name,p in table.items():
            k=bins[name]
            pitch=H*sample/((sample-1)*k)
            assert F(p)-A<=pitch<F(p)+A
            records[name]=dict(printed_m=float(p),bin=k,example_m=float(pitch),
                              half_open_grid_m=float(H/k),matches_half_open_grid=F(p)-A<=H/k<F(p)+A,
                              neighbor_m=[float(pitch*k/i) for i in (k-1,k+1)])
        out[key]=dict(solutions=sol,example_N=sample,records=records)
    assert not list(solutions({**VALUES['1'],**VALUES['2']}))
    return dict(tables=out,common_row_count_solutions=[],reference_H_m=1200,
                assumptions='N real rows including both endpoints, no padding, peak at positive integer bin k <= N/2, nearest 0.1 m rounding half up. N shared only within each table.',
                formula='P = H*N/((N-1)*k). Half-open row grid would give H/k.',
                difference_4a_b_m=7.9,relative_difference_pct=float(100*(1-F('52.3')/F('60.2'))),
                eq37_zc=676.3,eq39_zceff=523.7,table9_zc=523.7,table9_zceff=676.3,
                fraction_676_3=676.3/1200,H_if_676_3_recast_as_648=1200*648/676.3,
                limits='Arithmetic only. Does not identify row counts, phase, filter, original scan, absolute span or an underground target.')

# leave geometry, band and channels fixed across methods. Luminance uses the sRGB transfer function.
def on_screen(path):
    import numpy as np
    from PIL import Image
    from scipy.signal import detrend
    from scipy.ndimage import gaussian_filter
    from display import PLAN,sha,crop,palette
    plan=PLAN['Khafre']
    src=PLAN['sources'][plan['hvo']]
    if sha(path)!=src['sha256']:raise ValueError('Wrong frame')
    img=Image.open(path)
    assert list(img.size)==src['frame']
    im=np.array(img.convert('RGB'),float)
    target={'H':26,'V':14,'O':18}
    def score(power,k,lo,hi):
        q=power[lo:hi+1]
        assert np.all(np.isfinite(q)) and lo<=k<=hi and q.max()>0
        peak=int(lo+q.argmax())
        rival=int(max((i for i in range(lo,hi+1) if i!=k),key=power.__getitem__))
        return dict(top=peak,rank=int(1+sum(q>power[k])),rival=rival,
                    relative_power=float(power[k]/power[rival]),peak_over_median=float(q.max()/np.median(q)),
                    match=bool(k==peak and power[k]>power[rival]))
    def spectra(x):
        vertical=detrend(x.mean(axis=1),type='linear')
        yield 'line',np.abs(np.fft.rfft(vertical))**2
        smooth=gaussian_filter(x,1,mode='reflect')-gaussian_filter(x,5,mode='reflect')
        p=np.abs(np.fft.fft2(smooth))**2
        yield 'plane',p.max(axis=1)
        yield 'plane3',p[:,[0,1,2,3,-1,-2,-3]].max(axis=1)
    cases={}
    for j,ch in enumerate('HVO'):
        box=plan['channel'][j]
        pix=crop(im,box)/255
        linear=np.where(pix<=.04045,pix/12.92,((pix+.055)/1.055)**2.4)
        field=palette(im,box,plan['bars'][j])[0][0]
        for label,signal in zip(['bar','Y','R','G','B'],[field,linear@[.2126,.7152,.0722],*pix.transpose(2,0,1)]):
            for top,bottom in product(range(3),repeat=2):
                x=signal[top:len(signal)-bottom]
                for method,power in spectra(x):
                    for lo,hi in ((12,30),(8,40)):
                        tag=f'{label}/{top}/{bottom}/{method}/{lo}-{hi}'
                        cases.setdefault(tag,{})[ch]=score(power,target[ch],lo,hi)
    assert len(cases)==270
    def summary(d):
        return dict(settings=len(d),all_three=sum(all(x[ch]['match'] for ch in target) for x in d),
                    by_panel={ch:sum(x[ch]['match'] for x in d) for ch in target})
    return dict(source=src,inputs=plan['channel'],targets=target,primary=cases['bar/0/0/line/12-30'],
                grid_summary=summary(cases.values()),
                per_method={m:summary([v for key,v in cases.items() if key.split('/')[3]==m]) for m in ['line','plane','plane3']},
                convention='case = intensity / rows removed at top / rows removed at bottom / spectrum / inclusive bin band. Strongest single power, absolute lateral bin <= 3 for plane3. Rank 1 means strongest. Ties do not count. Y = linear sRGB relative luminance. RGB are display codes.',
                limits='Screen identity to original paper files unknown. Correlated settings. No conversion of slide cycles to geological meters. No access to original phase from a screen.',
                grid=cases)

if __name__=='__main__':
    p=ArgumentParser()
    s=p.add_mutually_exclusive_group(required=True)
    s.add_argument('image',nargs='?',type=Path)
    s.add_argument('--arithmetic',action='store_true')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    result=dict(arithmetic=reconstruct())
    if args.image:result['screen']=on_screen(args.image)
    contents=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if args.out:args.out.write_text(contents,encoding='utf-8')
    else:print(contents,end='')
