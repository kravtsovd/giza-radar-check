"""Training-stage matched-aperture diagnostics and a candidate map from CPHD to image pixels."""
from pathlib import Path
import argparse
import numpy as np
import json
from scipy import fft,stats
from native import H,C,SHAPE,A,R,ROOT,digest,core,coh,hann,SOURCES


def mapping(day):
    # the two shifts follow the zero-angle training sites only, independent of off-axis behavior.
    d=json.loads((ROOT/'native-calibration.json').read_bytes())['entries']
    e=next(t for t in d if t['angle']==0. and t['day']==day)
    y=np.array([r['offset_px'] for r in e['rows']])
    x=np.array([r['center'] for r in e['rows']])
    a=x[:,0]-x[-1,0]
    return dict(az_scale=1+float(a@y[:,0]/(a@a)),range_lag=float(y[:,1].mean()),az_lag=0.)


def angular_image(img,sc,angle,center,scale,off,lag=0.,width=H):
    # evaluate the limited spectrum by separable DFT. Preserve the complex carrier across fractional rows.
    g=sc.g
    da=g['col_sample_spacing']
    dr=g['row_sample_spacing']
    fc=2*sc.collect['radar']['center_frequency']/C
    ka=fft.fftfreq(SHAPE[0],da)[:,None]
    kr=fft.fftfreq(SHAPE[1],dr)[None,:]
    band=sc.im['processed_range_bandwidth']*.60/C
    theta=np.arctan2(scale*ka,fc+kr)
    mask=hann((theta-angle)/width)*hann(kr/band)
    keep0=np.flatnonzero(mask.any(axis=1))
    keep1=np.flatnonzero(mask.any(axis=0))
    assert len(keep0)>0 and len(keep1)>0
    ix=np.ix_(keep0,keep1)
    spec=img[ix]*mask[ix]
    radius=center[0]-g['scene_reference_point_row_col'][1]
    a=SHAPE[0]//2+A*scale+lag+(scale-1)*radius
    r=SHAPE[1]//2+R+off
    wx=np.exp(2j*np.pi*ka[keep0,0]*da)
    u=2j*np.pi*ka[keep0,0]*da
    v=2j*np.pi*kr[0,keep1]*dr
    assert np.allclose(abs(wx),1.)
    def at(shift=(0.,0.)):
        values=np.exp((a+shift[0])[:,None]*u)
        vcol=np.exp((r+shift[1])[None,:]*v[:,None])
        line=np.einsum('ij,jk->ik',values,spec)
        return np.einsum('ij,jk->ik',line,vcol)/np.prod(SHAPE)
    return at


def pair(y,z):
    c=coh(y,z)
    rho=float(stats.spearmanr(abs(y).ravel(),abs(z).ravel()).statistic)
    q=y.conj()*z
    slope=[]
    for axis in [0,1]:
        m=np.moveaxis(q,axis,0)
        slope.append(float(np.angle(np.vdot(m[:-1],m[1:]))))
    return dict(coherence=c,rho=rho,product_phase_step_rad=slope)


def calibrate(args):
    result=dict(calibration=digest((ROOT/'native-calibration.json').read_bytes()),
        code=digest(Path(__file__).read_bytes()),days={})
    for day in ['20240916','20241004']:
        m=mapping(day)
        print(day,m,flush=True)
        f=SOURCES['metadata'][day]
        sc=core.Scene(args.root/f['relative_path'].replace('_extended.json','.tif'))
        y=dict(map=m,rows=[])
        result['days'][day]=y
        for theta in [0.,-.04,.04,-.11,.11]:
            p=args.save/f'calibration_{day}_{theta}.npz'
            z=np.load(p,allow_pickle=False)
            stats0=[]
            for a,b,site in zip(z['rc'],z['raw'],[0,2,4,6,'origin']):
                field=fft.fft2(sc.read(a-np.array(SHAPE)//2,SHAPE),workers=1)
                s=angular_image(field,sc,theta,a,m['az_scale'],m['range_lag'],m['az_lag'])()
                r=pair(b,s)
                stats0.append([r['coherence'],r['rho']])
                y['rows'].append(dict(angle=theta,site=site,center=a.tolist(),**r))
            print(theta,np.round(np.min(stats0,axis=0),4),np.round(np.median(stats0,axis=0),4),flush=True)
        sc.f.close()
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--save',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    calibrate(ap.parse_args())

