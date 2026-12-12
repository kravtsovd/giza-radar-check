"""Public X50 geometry and line sampling for the December line comparison.

Inputs and conventions come from design.json. Pixels inside functions are
azimuth, range. The unmodified public reader exposes range, azimuth.
"""
from __future__ import annotations
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys

for env in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[env] = '1'
import numpy as np
from scipy import fft, ndimage, signal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'replay'))
import iceye

DESIGN = json.loads((HERE/'design.json').read_text())
G = DESIGN['geo']
LINE = np.array([G['GCF5'], G['GCF6']])
WGS84 = 6378137.
ECC2 = 1 - (1 - 1/298.257223563)**2
ORIGIN = np.array([29.97917982496438,31.134204028499084,75.])
Z = np.arange(.25,150,.5)

def check(path, expected):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError('Input differs from frozen digest: ' + path.name)

def xyz(point):
    a,b,h = np.asarray(point).T
    la,lo = np.radians(a),np.radians(b)
    n = WGS84 / np.sqrt(1 - ECC2*np.sin(la)**2)
    return np.stack(((n+h)*np.cos(la)*np.cos(lo),(n+h)*np.cos(la)*np.sin(lo),
                     (n*(1-ECC2)+h)*np.sin(la)),axis=-1)

def geodetic(x):
    x,y,z = x.T
    r = np.hypot(x,y)
    a = np.arctan2(z,r*(1-ECC2))
    for _ in range(8):
        n = WGS84 / np.sqrt(1-ECC2*np.sin(a)**2)
        a = np.arctan2(z+ECC2*n*np.sin(a),r)
    return np.column_stack((np.degrees(a), np.degrees(np.arctan2(y,x)), r/np.cos(a)-n))

def line(ends,p,total):
    return ends[0] + np.asarray(p)[:,None]/total * (ends[1]-ends[0])

def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)

def seconds(ts):
    return dt.datetime.fromisoformat(ts).timestamp()

def scene(folder,verify=True):
    digest, name = (HERE/'design.sha256').read_text().split()
    check(HERE/name,digest)
    if verify:
        for ext,sha in DESIGN['sha256'].items():
            check(folder/(DESIGN['scene']+'.'+ext),sha)
    product = iceye.Iceye(folder)
    assert product.cols==76182 and product.rows==29730
    assert product.properties['created']=='2026-09-11T07:03:44Z'
    return product

def locations(sc,offset=0,total=G['line_m']):
    v = xyz(LINE[:,:3])
    base = line(LINE[:,3:],np.arange(149),total)
    p = np.linspace(0,148,10)
    xs = line(v,p,total)
    az = unit(np.cross(xyz(ORIGIN+np.array([0,0,1]))-xyz(ORIGIN),v[1]-v[0]))
    rpc = lambda q: sc.rpc(geodetic(q))[:,::-1]
    refs = np.stack([line(LINE[:,3:],p,total) + rpc(xs+5*sign*az)-rpc(xs)
                     for sign in [1,-1]])
    pts = np.rint(np.vstack((base,refs.reshape(-1,2)))).astype(int)
    pts[:,0] += int(offset)
    return pts

def scale(sc,total=G['line_m'],slice_hz=0):
    p = sc.properties
    sat = p['iceye:orbit_states']
    center = (seconds(p['start_datetime'])+seconds(p['end_datetime']))/2
    t0 = np.array([seconds(state['time'])-center for state in sat])
    interp = lambda key,t: np.stack([np.interp(t,t0,u) for u in np.array([state[key] for state in sat]).T],axis=-1)
    origin = xyz(ORIGIN)
    up = unit(xyz(ORIGIN+np.array([0,0,1]))-origin)
    t = np.linspace(-16.193/2,16.193/2,8001)
    sight = unit(interp('position',t) - origin)
    az = unit(np.cross(sight[len(t)//2],up))
    freq = -2*p['sar:center_frequency']*p['sar:pixel_spacing_azimuth']*p['iceye:processing_prf']/299792458. * np.einsum('ij,j->i',sight,az)
    freq -= freq[len(t)//2]
    assert np.all(np.diff(freq)<0)
    time = np.interp(slice_hz+.5, freq[::-1],t[::-1])
    sat_xyz, vel = interp('position', time), interp('velocity',time)
    los = sat_xyz - line(xyz(LINE[:,:3]),np.arange(149),total)
    dist = np.linalg.norm(los,axis=1)
    u = unit(los)
    vperp = np.linalg.norm(vel-np.einsum('ij,j->i',u,vel)[:,None]*u,axis=1)
    s = .0807*dist*np.sqrt(1-np.einsum('ij,j->i',u,up)**2)/(2*vperp)
    return s

def read_strip(sc, low, high):
    # Retain double precision before computing differences of very similar looks.
    cols = sc.cols
    out = np.empty((cols,high-low),complex)
    assert sc.mapping['parameters']=={'scale':1,'exponent':.25}
    for block in range(low//512,(high-1)//512+1):
        lo = max(low,512*block)
        hi = min(high,512*(block+1))
        for j in range((cols+511)//512):
            i = block*((cols+511)//512)+j
            sc.f.seek(int(sc.tags[324][i]))
            data = np.frombuffer(sc.f.read(int(sc.tags[325][i])),dtype='<u2').reshape(512,512,2)
            k = min(512,cols-512*j)
            tile = data[lo%512:lo%512+(hi-lo),:k]
            x = (tile[:,:,0]*sc.scales[0][0]+sc.scales[0][1])**4
            theta = tile[:,:,1]*sc.scales[1][0]+sc.scales[1][1]
            out[512*j:512*j+k,lo-low:hi-low] = (x*np.exp(1j*theta)).T
    return out

def band_edit(slc, low, centers, mode):
    a0,r0 = LINE[0,3:]
    da,dr = LINE[1,3:]-LINE[0,3:]
    center = a0+(np.arange(slc.shape[1])+low-r0)*da/dr
    start,end = (190,355) if 'near' in mode else (510,675)
    before = [slc[a-64:a+64,r-low-64:r-low+64].copy() for a,r in centers]
    rng = np.random.default_rng(20261212)
    touched, power, changed, phase_error = 0,0.,0.,0.
    for j,c in enumerate(center):
        for sign in [-1,1]:
            idx = np.arange(int(c)-end-2,int(c)+end+3)
            depth = (idx-c)*sign
            inside = (depth>start) & (depth<end)
            idx,depth = idx[inside],depth[inside]
            taper = np.minimum(1,np.minimum(depth-start,end-depth)/14)
            weight = np.sin(.5*np.pi*taper)**2
            value = slc[idx,j]
            phase = 'phase' in mode
            factor = np.exp(1j*rng.uniform(-np.pi,np.pi,len(idx))*weight) if phase else 1-weight
            touched += len(value)
            power += np.vdot(value,value).real
            slc[idx,j] = value * factor
            changed += np.linalg.norm(slc[idx,j]-value)**2
            if phase:
                phase_error = max(phase_error, np.max(np.abs(np.abs(value)-np.abs(slc[idx,j]))))
    err = max(np.max(abs(slc[a-64:a+64,r-low-64:r-low+64]-x))
              for (a,r),x in zip(centers,before))
    assert err == 0
    return dict(changed_pixels=touched,original_power=float(power),delta_power=float(changed),
                max_original_chip_change=float(err),max_amplitude_error_phase_mode=float(phase_error))

def noise(slc):
    x = fft.fft2(slc,overwrite_x=True,workers=1)
    rng = np.random.default_rng(4)
    err = 0.
    for i in range(0,len(x),512):
        y = x[i:i+512]
        amp = np.abs(y)
        y[:] = amp * np.exp(1j*rng.uniform(-np.pi,np.pi,y.shape))
        err = max(err,np.max(abs(abs(y)-amp))/amp.max())
    return fft.ifft2(x,overwrite_x=True,workers=1),dict(max_relative_spectrum_amplitude_error=float(err))

def side_power(slc,low,pts,prf,s,delta,window):
    # Independent predictor using no complex phase.
    d = np.arange(3201)
    y = np.empty((len(pts),len(d)))
    for i,(a,r) in enumerate(pts):
        y[i] = sum((abs(slc[a+sign*d,r-low-16:r-low+16])**2).sum(axis=1) for sign in [-1,1])
    smoothed = ndimage.uniform_filter1d(y,round(prf/window),axis=1,mode='nearest')
    grid = Z[None,:]*prf*delta/s[:,None]
    return np.stack([[np.interp(z/k,d,l) for z,l in zip(grid,smoothed)] for k in np.arange(5,21)/10])

def spectrum(image,prf,f0,f1):
    # Independent rectangular-grid DFT, with three explicit Fourier checks.
    fr = np.arange(f0,f1+1)
    op = signal.ZoomFFT(len(image),(f0,f1+1),m=len(fr),fs=prf)
    X = np.empty((len(fr),image.shape[1]),complex)
    for k in range(0,image.shape[1],24):
        X[:,k:k+24] = op(image[:,k:k+24],axis=0)
    yi = np.array([0,len(fr)//2,len(fr)-1])
    xi = np.array([0,image.shape[1]//2,image.shape[1]-1])
    ref = np.einsum('ik,kj->ij',np.exp(-2j*np.pi/prf*np.outer(fr[yi],np.arange(len(image)))),image[:,xi])
    diff = np.linalg.norm(X[np.ix_(yi,xi)]-ref)/np.linalg.norm(ref)
    assert diff < 1e-8
    return X,float(diff)

def prepare(folder,out,mode='raw',offset=0,slice_hz=0,total=G['line_m'],span=2600,verify=True):
    sc = scene(folder,verify)
    p = sc.properties
    prf = p['iceye:processing_prf']
    spacing = sc.spacing[::-1]
    pts = locations(sc,offset,total)
    s = scale(sc,total,slice_hz)
    delta = 16.193/(.746*prf)
    true_dt = sc.T/p['iceye:processing_bandwidth_azimuth']
    lo,hi = pts[:,1].min()-64,pts[:,1].max()+64
    slc = read_strip(sc,lo,hi)
    qa = {}
    try:
        r,a = pts[0,::-1]
        check = sc.read([r-64,a-64],[128,128]).T
        local = slc[a-64:a+64,r-lo-64:r-lo+64]
        qa['product_reader_error'] = float(np.linalg.norm(check-local)/np.linalg.norm(local))
        assert qa['product_reader_error']<1e-6
    finally:
        sc.f.close()
    if mode=='noise':
        slc, change = noise(slc)
        qa.update(change)
    elif mode!='raw':
        assert not offset and mode in ('cut_near','cut_far','phase_near','phase_far')
        qa.update(band_edit(slc,lo,pts,mode))
    L = side_power(slc,lo,pts[:149],prf,s,delta,1300)
    first = slice_hz-span
    X,err = spectrum(slc,prf,first,slice_hz+span)
    qa.update(direct_dft_error=err,range_interval=[int(lo),int(hi)],median_s=float(np.median(s)),
              m_per_az_pixel=float(np.median(s)/prf/delta),dt_s_per_Hz=delta,metadata_dt_s_per_Hz=true_dt,
              central_pixels=pts[[0,74,131,142,148]].tolist(),flank_pixels=pts[149:].tolist())
    print(json.dumps(qa),flush=True)
    np.savez(out,mode=mode,offset=offset,line_m=total,slice_hz=slice_hz,pts=pts,s=s,delta=delta,true_dt=true_dt,
             prf=prf,spacing=spacing,lo=lo,first=first,X=X,L=L,qa=json.dumps(qa))

