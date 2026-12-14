"""Read the public pixel-scale demonstration at three times. No geolocation.
https://github.com/kravtsovd/giza-radar-check/issues/39
Use the 1280 x 720 Italian version wH792ihvbhk and FFmpeg.
"""
import argparse,json,hashlib,subprocess
from pathlib import Path
import numpy as np

VID='wH792ihvbhk'
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/39'
Y=np.arange(201,508)
X=np.arange(145,710)
C=X[9:-9]
A=427
TEST=(251,381)
SEG=[TEST,(201,251),(381,446),(446,508)]

def frame(path,t):
    s=subprocess.check_output(['ffmpeg','-nostdin','-loglevel','error','-threads','1','-ss',str(t),'-i',str(path),
            '-frames:v','1','-threads','1','-vcodec','rawvideo','-pix_fmt','rgb24','-f','rawvideo','pipe:1'])
    a=np.frombuffer(s,dtype=np.uint8).reshape(720,1280,3)
    return a.astype(float),hashlib.sha256(s).hexdigest()

def calibrate(f):
    bar=f[201:508,716:721].mean(axis=1)
    data=f[201:508,145:710]
    assert bar[0,0]>bar[0,2] and bar[-1,0]<bar[-1,2]
    def nearest(row):
        # compare all sampled bar rows, including colors missed by analytic approximations to jet.
        d=((row[:,None,:]-bar[None,:,:])**2).sum(2)
        ix=np.argmin(d,axis=1)
        return ix,np.sqrt(d[np.arange(len(ix)),ix])
    idx,error=map(np.stack,zip(*[nearest(r) for r in data]))
    return dict(bar_end_rgb=bar[[0,-1]].tolist(),median_rgb_distance=float(np.median(error)),
               p90_rgb_distance=float(np.quantile(error,.9))),.07*(1-idx/float(len(Y)-1)),data[:,:,0]-data[:,:,2]

def tick(y):
    return 200+(y-234)*1600./259

def measure(data):
    smooth=(data[:,2:]+data[:,1:-1]+data[:,:-2])/3
    dips=(smooth[:,:-16]+smooth[:,16:])/2-smooth[:,8:-8]
    assert dips.shape==(len(Y),len(C))
    def score(top,bottom):
        # No values from outside a band enter the ranking for that band.
        return dips[top-201:bottom-201].mean(axis=0)
    pick=int(np.argmax(score(*TEST)))
    def section(s,e):
        values=score(s,e)
        def at(x):
            k=x-int(C[0])
            v=float(values[k])
            return dict(x=x,mean_dip=v,rank_dip=int((values>v).sum()+1),rank_peak=int((values<v).sum()+1),
                    tie=int((values==v).sum()),rows_positive=int((dips[s-201:e-201,k]>0).sum()),
                    profile_median=float(np.median(dips[s-201:e-201,k])))
        return dict(first_y=s,last_y=e-1,tick_start=tick(s),tick_end=tick(e-1),
                center=at(A),locked=at(int(C[pick])),min_value=at(int(C[np.argmin(values)])),max_value=at(int(C[np.argmax(values)])))
    u=[section(i,min(508,i+20))for i in range(201,508,20)]
    return dict(n=len(C),selection=TEST,x=int(C[pick]),tests=[section(*a) for a in SEG],twenties=u,
                locked_at_rows=dips[:,pick].tolist(),center_at_rows=dips[:,A-int(C[0])].tolist(),
                scores=score(*TEST).tolist(),locations=C.tolist())

def read_frame(path,t):
    f,h=frame(path,t)
    q,v,r=calibrate(f)
    return dict(seconds=t,source='https://www.youtube.com/watch?v='+VID+'&t='+str(t)+'s',rgb24_sha256=h,bar=q,
            units_of_colorbar=measure(v),red_minus_blue=measure(r))

def run(a):
    result=dict(plan=PLAN,scope='No scale in metres. Each time samples the same published slide. Ranks use all possible centers including adjacent ones.',
        ticks=dict(y=[234,493],ordinate_px=[200,1800],slope=1600/259,plot_edge_reading_px=[tick(201),tick(507)]),
        frames=[read_frame(a.recording,t) for t in (8595,8585,8605)])
    value=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if a.verify:
        assert a.out.read_bytes()==value.encode()
    else:a.out.write_text(value)
    for f in result['frames']:
        print(f['seconds'],f['bar'])
        for m in ('units_of_colorbar','red_minus_blue'):
            j=f[m];print(m,j['x'],[(q['center']['rank_dip'],q['locked']['rank_dip'],round(q['locked']['mean_dip'],6))for q in j['tests']])
    print('sha256',hashlib.sha256(value.encode()).hexdigest())

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('recording',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--verify',action='store_true')
    run(p.parse_args())

