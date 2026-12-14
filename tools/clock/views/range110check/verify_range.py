#!/usr/bin/env python3
"""Verify the corrected pulse projection and test multiple stationary reflectors."""
import argparse
import cmath
import ctypes
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from urllib.request import Request, urlopen
from xml.etree import ElementTree
from zipfile import ZIP_STORED, ZipFile

import numpy as np

C = 299792458.
TAU = 2*math.pi
PLAN = 'https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688825735'
CORRECTION = 'https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688883066'


def read(work, name):
    return json.loads((work/(name+'.json')).read_text())


def member(path, name):
    """Read only selected parts of uncompressed NPY members, even in big archives."""
    with ZipFile(path) as z:
        info = z.getinfo(name+'.npy')
        assert info.compress_type == ZIP_STORED
    with path.open('rb') as f:
        f.seek(info.header_offset)
        h = f.read(30)
        assert h[:4] == b'PK\x03\x04'
        a, b = struct.unpack_from('<HH', h, 26)
        f.seek(a+b, 1)
        assert np.lib.format.read_magic(f) == (1,0)
        dims, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        assert not fortran and not dtype.hasobject
        return np.memmap(path, mode='r', shape=dims, dtype=dtype, offset=f.tell())


def get(url, offset, count):
    assert url.startswith('https://capella-open-data.s3.us-west-2.amazonaws.com/')
    assert 0 < count < 4_500_000
    end = offset+count-1
    with urlopen(Request(url,headers={'Range':f'bytes={offset}-{end}'}),timeout=25) as f:
        assert f.status == 206 and f.headers['Content-Range'].startswith(f'bytes {offset}-{end}/')
        data = f.read(count+1)
        assert len(data) == count
    return data


def source_header(url):
    h = get(url,0,1024).decode('ascii')
    header = {k:int(v) for k,v in re.findall(r'(\w+) := (\d+)',h)}
    raw = get(url,header['XML_BLOCK_BYTE_OFFSET'],header['XML_BLOCK_SIZE'])
    xml = ElementTree.fromstring(raw)
    for e in xml.iter():
        e.tag = e.tag.rsplit('}',1)[-1]
    assert [xml.findtext(k) for k in ('Global/SGN','Data/SignalArrayFormat',
                                      'Data/Channel/SignalArrayByteOffset')] == ['1','CI4','0']
    offsets = {e.tag:int(e.findtext('Offset')) for e in xml.find('PVP')}
    return dict(header=header,url=url,offsets=offsets,
                record_size=int(xml.findtext('Data/NumBytesPVP')),
                bins=int(xml.findtext('Data/Channel/NumSamples')),
                xml_sha256=sha256(raw).hexdigest())


def unit(x):
    return x/np.linalg.norm(x)


def block_pvp(source, image):
    ds, n, first = source['record_size'], image['count'], image['first']
    header = source['header']
    start = header['PVP_BLOCK_BYTE_OFFSET'] + first*ds
    assert start+n*ds <= header['SIGNAL_BLOCK_BYTE_OFFSET']
    raw = get(source['url'],start,n*ds)
    pvp = np.frombuffer(raw,dtype='>f8').reshape(n,ds//8)
    at = source['offsets']
    mid = n//2

    def vector(key):
        return pvp[:,at[key]:at[key]+3].astype(float)

    srp = vector('SRPPos')
    assert np.max(np.ptp(srp,axis=0)) < 1e-7
    center = srp.mean(axis=0)
    tx, rx = vector('TxPos')-center, vector('RcvPos')-center
    sight = unit(-tx[mid])
    up = unit(center/np.array([1,1,(1-1/298.257223563)**2]))
    rg = unit(sight-(sight @ up)*up)
    az = unit(np.cross(up,sight))
    if az @ vector('TxVel')[mid] < 0:
        az *= -1
    a = pvp[:,at['AmpSF']].astype(np.float32)
    step = pvp[:,at['SCSS']]
    first_freq = pvp[:,at['SC0']]
    assert np.all(a>0) and np.ptp(step)==np.ptp(first_freq)==0
    np.testing.assert_allclose([a.min(),a.max()],image['amp_sf'],rtol=1e-7)
    return dict(tx=tx,rx=rx,az=az,rg=rg,amp=a,df=float(step[0]),f0=float(first_freq[0]),
                pvp_sha256=sha256(raw).hexdigest())


def position(image, pv, pixel):
    y,x = pixel
    yc,xc = map(np.float32,image['center'])
    dy,dx = map(np.float32,image['spacing_m'])
    x = xc + dx*np.float32(x-image['shape'][1]//2)
    y = yc + dy*np.float32(y-image['native_rows']//2)
    return float(x)*pv['rg']+float(y)*pv['az']


def path(pv, target):
    return sum(np.linalg.norm(pv[k]-target,axis=1)-np.linalg.norm(pv[k],axis=1) for k in ('tx','rx'))


def moment(x, fc, df, n):
    z = df*np.asarray(x)/C
    # Explicit finite Fourier sum in closed form, including the half-bin phase.
    spread = np.ones_like(z)
    np.divide(np.sin(math.pi*n*z),n*np.sin(math.pi*z),out=spread,where=z!=0)
    return spread*np.exp((-1j*TAU*(fc-.5*df)/C)*np.asarray(x))


def complex_pair(x):
    return complex(x[0],x[1])


def to_pair(z):
    return [float(z.real),float(z.imag)]


def measure_gains(obs, std, h):
    p, d = obs
    u = std
    return np.vdot(u,p)/(len(u)*np.mean(abs(u)**2)), np.mean(d)/h


def energy_scale(work, row, info, position_log, point_file):
    r,c = row['meta']['pixel']
    block = row['block']
    sl = slice(r-12,r+12)
    im = member(work/(block+'.npz'),'image')
    measured = np.array(im[sl,c-16:c+16],dtype=np.complex128)
    coords = member(point_file,'cols')
    start = np.searchsorted(coords,c-16)
    np.testing.assert_array_equal(coords[start:start+32],np.arange(c-16,c+16))
    point = np.array(member(point_file,'images')[0,sl,start:start+32],dtype=np.complex128)
    norms = [float(np.vdot(x.ravel(),x.ravel()).real) for x in (measured,point)]
    peak = float(info['normalized']['image']['max_abs'])
    physical = peak*math.sqrt(norms[0]/norms[1])
    values = [position_log['measured_core_energy'],position_log['unit_point_core_energy'],
              row['meta']['image_max']**2*position_log['measured_core_energy'],
              row['meta']['unity_scale']]
    check = [*norms,physical**2*norms[1],physical]
    return physical,max(abs(a/b-1.) for a,b in zip(values,check))


def crossing(c, p):
    """The endpoints of an inequality c + Re(p exp(i theta)) <= 0."""
    if abs(p) == 0 or abs(c) > abs(p):
        return []
    theta = math.acos(float(np.clip(-c/abs(p),-1,1)))
    angle = cmath.phase(p)
    return [(theta-angle)%TAU,(-theta-angle)%TAU]


def continuous_area(a,b,f,g,r):
    u = abs(a)**2 + abs(f*r)**2
    p = 2*r*a.conjugate()*f
    v = abs(b-a)**2 + abs((g-f)*r)**2 - .25*u
    h = 2*r*(b-a).conjugate()*(g-f)-.25*p
    constraints = ((v,h), (.25*r*r-u,-p), (u-2.25*r*r,p))
    ends = sorted({0.,TAU} | {x for k,z in constraints for x in crossing(k,z)})

    def accept(t):
        return all(k+(z*cmath.exp(1j*t)).real <= 1e-13 for k,z in constraints)

    good = [(hi-lo,accept((lo+hi)/2)) for lo,hi in zip(ends,ends[1:])]
    area = sum(w for w,yes in good if yes)/TAU
    return area,any(yes for _,yes in good) or any(accept(t) for t in ends),all(
        k+abs(z) <= 1e-13 for k,z in constraints)


def masks(mode, physical, phase, powers):
    a,b = [complex_pair(v)/physical for v in mode['complex_gains']]
    p = np.sqrt(powers)[:,None]
    z = p*np.exp(1j*np.asarray(phase)*math.pi/180.)[None,:]
    data = {}
    for key, (f,g) in mode['templates'].items():
        f,g = complex_pair(f),complex_pair(g)
        u,v = a + f*z,b + g*z
        keep = abs(u)>0
        ratio = np.full_like(u,np.nan)
        np.divide(v,u,where=keep,out=ratio)
        good = keep & (abs(ratio-1.)<=.5)
        calibrated = good & (abs(u)/p>=.5) & (abs(u)/p<=1.5)
        data[key] = dict(ratio=good,both=calibrated)
        for t, flag in data[key].items():
            assert [''.join(map(str,r.astype(int))) for r in flag] == mode['masks'][key][t]
    paired = data['movement']['both'] & ~data['stationary_copy']['both']
    assert [''.join(map(str,r.astype(int))) for r in paired] == mode['paired']
    every = []
    four_area = []
    for power in powers:
        r = math.sqrt(power)
        all_motion = continuous_area(a,b,1,1,r)[2]
        any_copy = continuous_area(a,b,1,0,r)[1]
        every.append(all_motion and not any_copy)
        f,g=map(complex_pair,mode['templates']['four'])
        four_area.append(continuous_area(a,b,f,g,r)[0])
    assert every == mode['every_phase']
    assert (paired.sum(1)>=23).tolist() == mode['simultaneous23']
    assert bool(a and abs(b/a-1.)<=.5) == mode['background_pass']
    disk = 4*b/3
    stable = max(2*abs(a),abs(a)+2*abs(b-a),abs(a-disk)+abs(disk)/2)**2
    assert abs(stable/mode['all_larger_power_bound']-1) < 1e-12
    f,g=map(complex_pair,mode['templates']['four'])
    return dict(paired=paired.sum(1).tolist(),every=every,grid_23=(paired.sum(1)>=23).tolist(),
                stable_power_bound=stable,four_ratio=data['four']['ratio'].sum(1).tolist(),
                four_calibrated=data['four']['both'].sum(1).tolist(),four_phase_share=four_area,
                four_limit_first_gain=float(abs(f)),four_limit_ratio_error=float(abs(g/f-1)),
                four_limit_pass=bool(.5<=abs(f)<=1.5 and abs(g/f-1)<=.5))


def equivalent_calls(counter, mode, physical, phases, powers):
    a,b = [complex_pair(v)/physical for v in mode['complex_gains']]
    r = np.sqrt(powers)[:,None]
    z = r*np.exp(1j*np.asarray(phases)*math.pi/180.)[None,:]
    f,g = map(complex_pair,counter['gains'])
    reference = mode['masks']['movement']['both']
    for label, norm in (('as_matched',1.),('unit_energy',math.sqrt(counter['mean_echo_energy']))):
        u,v = a+f*z/norm,b+g*z/norm
        calls = (abs(u)>=.5*r) & (abs(u)<=1.5*r) & (abs(v-u)<=.5*abs(u))
        masks_out = [''.join(map(str,row.astype(int))) for row in calls]
        counter[label+'_same_calls'] = masks_out==reference
        assert masks_out==reference


def two_static(pv, center, base, delta, m, v, mc, u, omega):
    # Two fixed cross-range points. Solve their pulse gains to match only the tested coordinates.
    s = [.01,-.01]
    shifts = [path(pv,center+x*pv['rg'])-base for x in s]
    first = [mc(x) for x in shifts]
    fast = [mc(x-delta) for x in shifts]
    last = [z-np.conj(m)*h for z,h in zip(fast,first)]
    det = first[0]*last[1]-first[1]*last[0]
    active = abs(det)>1e-16
    w0 = np.empty_like(m)
    w1 = np.empty_like(m)
    w0[active] = ((m*last[1]-v*first[1])[active])/det[active]
    w1[active] = ((v*first[0]-m*last[0])[active])/det[active]
    w0[~active] = (m/first[0])[~active]
    w1[~active] = 0
    mean_echo = w0*first[0]+w1*first[1]
    dq = w0*last[0]+w1*last[1]
    g0,g1 = measure_gains([mean_echo,dq],u,np.mean(v))
    diff = w0*fast[0]+w1*fast[1]
    energy = (abs(w0)**2+abs(w1)**2+
              2*(w0*w1.conj()*mc(shifts[0]-shifts[1])).real)
    err2 = energy+1-2*diff.real
    assert err2.min()>-1e-12
    coefficient = np.r_[abs(w0),abs(w1)]
    idx = np.array([0,len(m)//4,len(m)//2,3*len(m)//4,len(m)-1])
    fixed_sample = sum(w[idx,None]*np.exp(-1j*x[idx,None]*omega) for w,x in zip((w0,w1),shifts))
    motion_sample = np.exp(-1j*delta[idx,None]*omega)
    sample_error = np.abs(np.mean(abs(fixed_sample-motion_sample)**2,axis=1)-err2[idx])
    assert max(sample_error)<1e-12

    def condition(mass_scale):
        valid = active & (mass_scale>0)
        d = abs(det[valid])/mass_scale[valid]
        trace = (abs(first[0][valid])**2+abs(first[1][valid])**2+
                 (abs(last[0][valid])**2+abs(last[1][valid])**2)/mass_scale[valid]**2)
        high = (trace+np.sqrt(np.maximum(trace**2-4*d*d,0)))/2
        ratio = high/d
        return [float(np.median(ratio)),float(max(ratio))]

    return dict(spacing_cm=2.0, maximum_coefficient=float(max(abs(w0).max(),abs(w1).max())),
                median_coefficient=float(np.median(coefficient)),
                maximum_fixed_two_way_path_mm=float(1000*max(abs(x).max() for x in shifts)),
                median_and_max_condition_original=condition(np.ones_like(m.real)),
                median_and_max_condition_unit_delay=condition(np.sqrt(np.maximum(v,0))),
                min_nonzero_determinant=float(min(abs(det[active]))),
                rank_deficient_pulses=int(np.sum(~active)),
                mean_echo_energy=float(energy.mean()),
                spectrum_relative_rms=float(np.sqrt(np.maximum(err2,0).mean())),
                gains=[to_pair(g0),to_pair(g1)],
                full_spectrum_spotcheck_max_energy_difference=float(max(sample_error)),
                max_pulse_mean_error=float(max(abs(mean_echo-m))),
                max_delay_moment_error=float(max(abs(dq-v))))


def spot_raw(kernel,source,pv,image,delays,physical):
    # Three pulses from the public archive. Only aggregate error is returned.
    bins = source['bins']
    n = [0,image['count']//2,image['count']-1]
    start = source['header']['SIGNAL_BLOCK_BYTE_OFFSET']
    first = image['first']
    values = [np.frombuffer(get(source['url'],start+4*bins*(first+i),4*bins),dtype='>i2')
              .reshape(bins,2) for i in n]
    z = np.asarray(values,dtype=np.int16)
    lengths = np.ascontiguousarray(delays[:,n].T)
    out = np.zeros((len(n),3),dtype=np.complex128)
    kernel(z.ctypes.data,len(n),bins,lengths.ctypes.data,TAU*pv['f0']/C,TAU*pv['df']/C,out.ctypes.data)
    w = TAU*(pv['f0']+pv['df']*np.arange(bins))/C
    iq = z[:,:,0].astype(float)+1j*z[:,:,1].astype(float)
    sf = pv['amp'][n,None].astype(float)
    direct = np.mean((iq*sf)[:,None,:]*np.exp(1j*lengths[:,:,None]*w),axis=2)
    error = float(max(abs(direct-out*sf).ravel())/np.mean(abs(iq*sf)))
    injected = np.exp(-1j*lengths[:,2,None]*w)
    scaled = (iq+(physical/sf)*injected)*sf
    raw_error = float(max(abs(scaled-(iq*sf+physical*injected)).ravel())/
                      np.mean(abs(iq*sf+physical*injected)))
    assert error < 2e-9 and raw_error < 1e-12
    return dict(pulses=len(n),signal_bytes=len(n)*bins*4,kernel_relative_error=error,
                raw_integer_to_scaled_injection_error=raw_error)


def run(work, kernel):
    spec = read(work,'independent_range')
    split = read(work,'independent_split')
    assert spec['plan']==PLAN and spec['conversion']==CORRECTION
    assert spec['source']==sha256((work/'independent_split.json').read_bytes()).hexdigest()
    cache = {}
    blocks = {}
    out = []
    for row, ref in zip(spec['rows'],split['rows'],strict=True):
        stamp, site, mi = row['block'],row['id'],row['meta']
        assert (stamp,site)==(ref['block'],ref['id'])
        if stamp not in blocks:
            info = read(work,stamp)
            url = info['source']
            if url not in cache:
                cache[url] = source_header(url)
            source = cache[url]
            blocks[stamp] = dict(pv=block_pvp(source,info),info=info,source=source)
        block = blocks[stamp]
        pv, info, source = block['pv'],block['info'],block['source']
        assert pv['df']==mi['step'] and source['bins']==mi['bins']
        assert pv['f0']+mi['step']*mi['bins']/2==mi['fc']
        center = position(info,pv,mi['pixel'])
        point_file = work/f'{stamp}_point_{site}.npz'
        delays = member(point_file,'delay')
        static = path(pv,center)
        np.testing.assert_allclose(static,delays[0],atol=5e-9,rtol=0)
        fixed = [path(pv,center+k*ref['nominal_spacing_m']*pv['az'])-static for k in (-2,-1,1,2)]
        mc = lambda x: moment(x,mi['fc'],mi['step'],mi['bins'])
        omega = TAU*(pv['f0']+pv['df']*np.arange(mi['bins']))/C
        F = .5*sum(mc(x) for x in fixed)
        point_log = next(v for v in read(work,stamp+'_point')['sites'] if v['position']['id']==site)
        physical, scale_error = energy_scale(work,row,info,point_log,point_file)
        data = dict(block=stamp,site=site,scale_error=scale_error,scale=physical,
                    image_max=mi['image_max'],modes={})
        if kernel is not None and site=='kh_disc':
            data['raw_spot_check'] = spot_raw(kernel,source,pv,info,delays,physical)
        for j, label in enumerate(('1','10'),1):
            mode = row['modes'][label]
            delta = delays[j]-delays[0]
            M = mc(delta)
            u = M-np.mean(M)
            v = 1-np.abs(M)**2
            test = float(np.mean(v))
            A,B = measure_gains([F,.5*sum(mc(x-delta) for x in fixed)-M.conj()*F],u,test)
            A0,B0 = map(complex_pair,mode['templates']['four'])
            check = max(abs(A-A0),abs(B-B0))
            mh = masks(mode,physical,spec['phases'],spec['powers'])
            counter = two_static(pv,center,static,delta,M,v,mc,u,omega)
            equivalent_calls(counter,mode,physical,spec['phases'],spec['powers'])
            mh.update(energy_in_D=test,energy_error=abs(test-mode['energy_in_D']),
                      mean_time_change_error=abs(np.mean(abs(u)**2)-mode['energy_in_M_time_change']),
                      four_template_error=float(check), rms_path_mm=float(np.sqrt(np.mean(delta**2))*1000),
                      symmetric_static_two=counter)
            assert check<2e-8 and mh['energy_error']<1e-13
            data['modes'][label] = mh
        out.append(data)
    receipts = {k:dict(url=v['source']['url'],pvp_sha256=v['pv']['pvp_sha256'],
                        xml_sha256=v['source']['xml_sha256']) for k,v in blocks.items()}
    summary = {}
    for label in ('1','10'):
        modes = [u['modes'][label] for u in out]
        sites = {k:max(u['modes'][label]['stable_power_bound'] for u in out if u['site']==k)
                 for k in sorted({u['site'] for u in out})}
        phases = {'grid_23': [], 'every': []}
        for criterion in phases:
            for j,power in enumerate(spec['powers']):
                keep = {site for site in sites if all(
                    all(r['modes'][label][criterion][j:]) for r in out if r['site']==site)}
                if len(keep)>=3:
                    phases[criterion].append(power)
        assert phases['grid_23'][0]==spec['table'][label]['threshold']
        assert phases['every'][0]==spec['table'][label]['continuous']
        # A pass at the bound itself can be open if the stationary disk touches.
        summary[label] = dict(
            power_bound_for_three_sites=sorted(sites.values())[2],
            power_bound_all_sites=max(sites.values()), site_bounds=sites,
            lowest_power_three_sites_grid_23=phases['grid_23'][0],
            lowest_power_three_sites_every_phase=phases['every'][0],
            every_all_blocks=[p for j,p in enumerate(spec['powers']) if all(u['every'][j] for u in modes)],
            all_block_pairs=[sum(u['paired'][j] for u in modes) for j in range(len(spec['powers']))],
            four_ratio=[sum(u['four_ratio'][j] for u in modes) for j in range(len(spec['powers']))],
            four_calibrated=[sum(u['four_calibrated'][j] for u in modes) for j in range(len(spec['powers']))],
        )
    return dict(plan=PLAN,correction=CORRECTION,powers=spec['powers'],summary=summary,rows=out,receipts=receipts)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--kernel',type=Path,help='Optional released C++ file for a public pulse spot check')
    args=p.parse_args()
    if args.kernel:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            so=Path(folder)/'range_check.so'
            subprocess.run(['c++','-shared','-std=c++17','-O2','-fPIC',str(args.kernel),'-o',str(so)],check=True)
            fn=ctypes.CDLL(str(so)).three
            P=ctypes.c_void_p
            fn.argtypes=[P,ctypes.c_int,ctypes.c_int,P,ctypes.c_double,ctypes.c_double,P]
            fn.restype=None
            result=run(args.work,fn)
    else:
        result=run(args.work,None)
    print(json.dumps(result,indent=2,allow_nan=False))
