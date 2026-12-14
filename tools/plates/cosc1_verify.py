"""Check the 31-receiver result with a direct median and linear interpolation.
Source https://doi.org/10.5880/GFZ.4.2.2020.010. Read cosc1_median.py for the protocol.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.signal import sosfiltfilt,butter
from numpy.lib.stride_tricks import sliding_window_view
from cosc1 import read, distance

FOLDER=Path(__file__).resolve().parent

def verify(archive):
    z,raw,_,_=read(archive)
    p=np.array(json.loads((FOLDER/'cosc1_first.json').read_text())['first']['curve_ms'])
    obs=json.loads((FOLDER/'cosc1_median.json').read_text())
    paths=np.array(obs['times'])
    times=np.arange(713,858)
    yy=sosfiltfilt(butter(4,[25,150],fs=1000,btype='band',output='sos'),raw,axis=-1)
    assert np.array_equal(paths,times[7:-7])
    # do not use the median program's interpolation, stacking or order-statistic routines.
    report={}
    for label,(zmin,zmax) in zip("ABC",[(950,1374),(1376,1800),(1802,2050)],strict=True):
        use=np.where((zmin<=z)&(z<=zmax))[0]
        a=p[use]
        axis=np.arange(yy.shape[1])
        lag=np.arange(-20,800)
        field=np.array([np.interp(lag+p[i],axis,yy[i])for i in use])
        rms=np.array([np.linalg.norm(np.interp(paths-p[i],axis,yy[i]))/np.sqrt(131) for i in use])
        removed=np.median(sliding_window_view(field,31,axis=0),axis=2)
        residual=field[15:-15]-removed
        d=a[15:-15]
        rec=obs['blocks'][label]
        diff=[]
        for choice,data in [('input',field[15:-15]),('removed',removed),('residual',residual)]:
            v=rec['scores'][choice]
            for q in range(-30,31):
                origin=d.mean()+(d-d.mean())*(q/20)+d
                assert min(times)-origin.max()>lag[0] and max(times)-origin.min()<lag[-1]
                y=np.stack([np.interp(times-off,lag,tr) / amp for off,tr,amp in zip(origin,data,rms[15:-15],strict=True)]).mean(axis=0)
                test=np.mean(sliding_window_view(y*y,15),axis=1)
                diff.extend(abs(test-np.array(v['grid'][q+30])))
        el=rec['scores']['residual']['best_up']['t_ms']
        report[label]=dict(n=len(diff),max_abs_error=float(max(diff)),converted=distance(z,p,el))
        assert len(diff)==61*3*131 and max(diff)<1e-10
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    r=verify(a.archive)
    print(r)
    a.out.write_text(json.dumps(r,indent=1)+'\n')
