"""Diagnose the training mismatch only. No evaluation sites or transfer angles."""
from native import getscene,grid,raw_view,look,SHAPE,ROOT,locked,digest,A,R,coh,cut
import numpy as np
import json
import argparse
from pathlib import Path
from scipy import fft,signal,stats
import time


def sites(st):
    z=grid(st,[0,2,4,6])
    z['sites'].append('origin')
    g=st['sc'].g
    z['rc']=np.vstack([z['rc'],np.array(g['scene_reference_point_row_col'])[::-1]])
    z['a']=np.vstack([z['a'],A*g['col_sample_spacing']])
    z['r']=np.vstack([z['r'],R*g['row_sample_spacing']])
    return z


def peak(z,x):
    # coarse complex correlation in native pixels. Quadratic interpolation of magnitude estimates an offset, never a copied value.
    y=z[::8].astype('D')
    power=signal.fftconvolve(abs(y)**2,np.ones(x.shape),mode='valid')
    field=signal.fftconvolve(y,x[::-1,::-1].conj(),mode='valid')
    den=np.sqrt(np.maximum(1.e-15,power))*np.linalg.norm(x)
    c=abs(field)/den
    p,q=np.unravel_index(np.argmax(c),c.shape)
    mid=np.array(c.shape)//2
    assert abs(c[tuple(mid)]-coh(cut(z),x))<1e-6
    assert 0<p<len(c)-1 and 0<q<c.shape[1]-1
    u,v=np.mgrid[-1:2,-1:2]
    basis=np.c_[u.ravel(),v.ravel(),.5*u.ravel()**2,.5*v.ravel()**2,u.ravel()*v.ravel(),np.ones(9)]
    j,k,s,t,h,b=np.linalg.lstsq(basis,c[p-1:p+2,q-1:q+2].ravel(),rcond=None)[0]
    sub=np.linalg.solve(np.array([[s,h],[h,t]]),[-j,-k])
    if max(abs(sub))>1:sub=np.zeros(2)
    pos=np.array([p,q])-mid
    offset=(pos+sub)*[8.,1.]
    fc=c[p,q]
    shift=pos*[8,1]
    return dict(coarse_px=shift.tolist(),offset_px=offset.tolist(),coherence=float(fc),
                rho=float(stats.spearmanr(abs(x).ravel(),abs(cut(z,shift)).ravel()).statistic),
                origin=float(c[tuple(mid)]),coarse_phase_rad=float(np.angle(field[p,q])))


def calibrate(info,angle,z,save):
    x,summary=raw_view(info,z,angle)
    sc=info['sc']
    data=[]
    for i,num in enumerate(z['sites']):
        rc=z['rc'][i]
        img=fft.fft2(sc.read(rc-np.array(SHAPE)//2,SHAPE),workers=1)
        y=look(sc,rc,angle,1,image=img)
        est=peak(y,x[0,i])
        row=dict(site=num,center=rc.tolist(),a_m=float(z['a'][i,len(A)//2]),r_m=float(z['r'][i,len(R)//2]),**est)
        data.append(row)
    print(info['day'],angle,' '.join('%.1f/%.1f/%.2f'%(*r['offset_px'],r['coherence']) for r in data),flush=True)
    save.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(save/f"calibration_{info['day']}_{angle}.npz",rc=z['rc'],raw=x[0])
    return dict(day=info['day'],angle=angle,pulses=summary,rows=data)


def run(args):
    locked()
    pins={k:digest((ROOT/k).read_bytes()) for k in ['native-calibration-plan.json','native.py','native-train.json','registration.py']}
    for day in args.days:
        info=getscene(args.work,args.root,args.raw,day)
        z=sites(info)
        for theta in args.angles:
            assert theta in (0.,.04,-.04,.11,-.11)
            p=args.save/f"calibration_{day}_{theta}.json"
            if p.exists():
                assert json.loads(p.read_bytes())['pins']==pins
                continue
            start=time.monotonic()
            entry=calibrate(info,theta,z,args.save)
            p.write_text(json.dumps(dict(pins=pins,entry=entry),indent=2,allow_nan=False)+'\n')
            print('elapsed',round(time.monotonic()-start,1),flush=True)
        info['sc'].f.close()
    if args.out:
        entries=[]
        for day in ['20240916','20241004']:
            for theta in [0.,-.04,.04,-.11,.11]:
                p=args.save/f"calibration_{day}_{theta}.json"
                rec=json.loads(p.read_bytes())
                assert rec['pins']==pins
                entries.append(rec['entry'])
        args.out.write_text(json.dumps(dict(pins=pins,entries=entries),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--raw',type=Path,required=True)
    ap.add_argument('--save',type=Path,required=True)
    ap.add_argument('--days',nargs='+',default=['20240916','20241004'])
    ap.add_argument('--angles',nargs='+',type=float,default=[0.,-.04,.04,-.11,.11])
    ap.add_argument('--out',type=Path)
    run(ap.parse_args())

