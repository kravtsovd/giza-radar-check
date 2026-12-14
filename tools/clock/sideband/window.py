#!/usr/bin/env python3
"""PVP-only harmonic analysis of #33. No CPHD SIGNAL access or injected run results."""

import hashlib
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.special import j0, jn_zeros, jv

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
C = 299792458.0
A = 6378137.0
F = 1/298.257223563
E2 = F*(2-F)
BLOCKS = ((20240916,100000),(20241004,100000),(20240916,216384),(20241004,216384))
RADII = (0.,1.,10.)
SCAN_HZ = [0.0,0.5,1.,2.,5.,10.,15.,20.,25.,30.,40.,50.,60.,80.,100.]
ZERO = float(jn_zeros(0,1)[0])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def geometry_rows(day, start):
    key = "capella-cphd-sep" if day==20240916 else "capella-cphd-oct"
    source = ROOT/"pulse_work"/key
    xml_bytes = (source/"source.xml").read_bytes()
    xml = ET.fromstring(xml_bytes)
    for node in xml.iter():
        node.tag=node.tag.split("}")[-1]
    count=16384
    stride=int(xml.findtext("Data/NumBytesPVP"))
    with (source/"pvp.bin").open("rb") as stream:
        stream.seek(start*stride)
        raw=stream.read(count*stride)
    pvp=np.frombuffer(raw,dtype=">f8").reshape(count,stride//8)

    def field(name,size=1):
        offset=int(xml.findtext(f"PVP/{name}/Offset"))
        part=pvp[:,offset:offset+size].astype(float)
        return part[:,0] if size==1 else part

    t=field("TxTime")
    receive=field("RcvTime")
    tx,rx,v,rp=(field(name,3) for name in ("TxPos","RcvPos","TxVel","SRPPos"))
    amp=field("AmpSF")
    ref=rp.mean(axis=0)
    up=unit(ref/np.array([1.,1.,1.-E2]))
    look=unit(ref-tx[count//2])
    rg=unit(look-np.dot(look,up)*up)
    az=unit(np.cross(up,look))
    if np.dot(az,v[count//2])<0:
        az=-az
    n=int(xml.findtext("Data/Channel/NumSamples"))
    scss,sc0=field("SCSS"),field("SC0")
    assert np.ptp(scss)==np.ptp(sc0)==0
    fc=float(sc0[0]+scss[0]*(n//2))
    pulse_width=xml.findtext("TxRcv/TxWFParameters/PulseLength")
    assert xml.findtext("Global/DomainType")=="FX" and xml.findtext("Global/SGN")=="1"
    signal_offset=int(xml.findtext("PVP/SIGNAL/Offset"))
    signal=pvp[:,signal_offset].view(">i8")
    assert np.all(signal==1)
    return dict(t=t,tx=tx-ref,rx=rx-ref,v=v,ref=ref,up=up,rg=rg,az=az,amp=amp,n=n,fc=fc,
                sc0=float(sc0[0]),step=float(scss[0]),xml_sha256=sha(xml_bytes),
                pvp_block_sha256=sha(raw),half_travel_s=(receive-t)/2,
                pulse_width_s=None if not pulse_width else float(pulse_width))


def earth(lat,lon,z):
    w=A/np.sqrt(1-E2*np.sin(lat)**2)
    return np.array([(w+z)*np.cos(lat)*np.cos(lon),(w+z)*np.cos(lat)*np.sin(lon),
                     (w*(1-E2)+z)*np.sin(lat)])


def frame(g):
    X,Y,Z=g["ref"]
    rho=float(np.hypot(X,Y))
    lon=np.arctan2(Y,X)
    lat=np.arctan2(Z,rho*(1-E2))
    for _ in range(10):
        w=A/np.sqrt(1-E2*np.sin(lat)**2)
        lat=np.arctan2(Z+E2*w*np.sin(lat),rho)
    h=rho/np.cos(lat)-w
    east=np.array([-np.sin(lon),np.cos(lon),0])
    north=np.cross([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],east)
    lat_p,lon_p=np.deg2rad([29.976128,31.130589])
    center=earth(lat_p,lon_p,h)-g["ref"]
    return center,east,north


def ky(g,point,idx):
    tx=unit(g["tx"][idx]-point)
    rx=unit(g["rx"][idx]-point)
    return -g["fc"]/C*np.sum((tx+rx)*g["az"],axis=-1)


def bank_geometry(g,m,center,east,north,az_spacing):
    axis=np.linspace(-215.3/2,215.3/2,m["column_count"])
    e,n=np.meshgrid(axis,axis)
    h=136.4*(1-2*np.maximum(abs(e),abs(n))/215.3)
    surface=center+e.ravel()[:,None]*east+n.ravel()[:,None]*north+h.ravel()[:,None]*g["up"]
    edge_idx=np.array([0,len(g["t"])-1])
    lo_hi=ky(g,surface[:,None,:],edge_idx)
    dk=1/(m["rows"]*az_spacing)
    low=math.ceil(np.min(lo_hi,axis=1).max()/dk)
    high=math.floor(np.max(lo_hi,axis=1).min()/dk)
    size=high-low+1
    n=m["mask"]
    sep=m["separation"]
    step=m["steps"]
    K=(size-n-sep)//step+1
    assert K==m["pairs"]
    span=(K-1)*step+sep+n
    first=low+sep//2+n//2+(size-span)//2
    return dk,first+step*np.arange(K),low,high


def time_at_bins(g,position,k):
    idx=np.unique(np.r_[np.arange(0,len(g["t"]),8),len(g["t"])-1])
    nodes=ky(g,position,idx)
    if nodes[-1]<nodes[0]:
        idx=idx[::-1]
        nodes=nodes[::-1]
    assert np.all(np.diff(nodes)>0)
    if np.min(k)<nodes[0] or np.max(k)>nodes[-1]:
        raise ValueError("Requested model bins not supported at point")
    return np.interp(k,nodes,idx)


def lerp_pvp(values,j):
    lower=np.minimum(np.floor(j).astype(int),len(values)-2)
    alpha=j-lower
    if values.ndim>1:
        alpha=alpha[:,None]
    return values[lower]+alpha*(values[lower+1]-values[lower])


def phase_trajectory(g,point,k,depth):
    j=time_at_bins(g,point,np.r_[0.,k])
    t=lerp_pvp(g["t"],j)[1:]
    platform=lerp_pvp((g["tx"]+g["rx"])/2,j)
    v0=lerp_pvp(g["v"],j[:1])[0]
    los=unit(point-platform[0])
    tangent=unit(v0-los*np.dot(v0,los))
    base=(platform[1:]-platform[0])@tangent
    radial=platform[1:]-point
    R=np.linalg.norm(radial,axis=1)
    sin=np.sqrt(1-((radial@g["up"])/R)**2)
    slope=np.diff(base)/np.diff(t)
    index=min(depth,2.4)/0.036858797794585174 + max(depth-2.4,0)/0.08074816571554078
    theta=(4*np.pi*np.r_[slope[0],slope]/(R*sin))*t*index
    return t,theta


def phase_interp(phase_time,phase,t):
    order=np.argsort(phase_time)
    t0=phase_time[order]
    phi=phase[order]
    k=np.clip(np.searchsorted(t0,t)-1,0,len(t0)-2)
    return phi[k]+(t-t0[k])*(phi[k+1]-phi[k])/(t0[k+1]-t0[k])


def mv(values,mask):
    ext=np.pad(np.cumsum(values,axis=0),((1,0),)+((0,0),)*(values.ndim-1))
    return ext[mask:]-ext[:-mask]


def quantile(values):
    return np.quantile(values,[0,.05,.5,.95,1]).tolist()


def harmonic_response(t,dt,mask,sep,offset_a,offset_b,amp,hz):
    t0=t.mean()
    w=np.exp(2j*np.pi*hz*(t-t0))
    a=mv(amp*w,mask)/mv(amp,mask)
    a=a[offset_b]-a[offset_a]
    ideal=abs(uniform_op(hz,dt,mask,sep))
    return dict(hz=hz,uniform_bin_exact_gain=float(ideal),pvp_weighted_gain_quantiles=quantile(abs(a)))


def uniform_op(hz,dt,mask,sep):
    cycles=np.asarray(hz)*dt
    aliased=(cycles+.5)%1-.5
    return 2j*np.sin(np.pi*sep*cycles)*np.sinc(mask*aliased)/np.sinc(aliased)


def nonlinear_nominal_harmonic(hz,dt,mask,sep,mu):
    n=np.arange(-28,29)
    coefficient=jv(n,mu)*uniform_op(n*hz,dt,mask,sep)
    return float(np.linalg.norm(coefficient))


def verify_formulae():
    n=np.arange(-16,16)
    x=np.linspace(-.12,.12,13)
    reference=(np.exp(2j*np.pi*x[:,None]*n)*np.hamming(len(n))).sum(axis=1)
    error_hamming=float(np.max(abs(reference-hamming_delay(x,len(n)))))
    widths=(127,131)
    f,step,sep=31.2,.00438,6
    errors=[]
    for width in widths:
        t=(np.arange(width)-width//2)*step
        phi=np.linspace(0,2*np.pi,360,endpoint=False)
        omega=2*np.pi*f
        angles=phi[:,None]+omega*t
        a=np.exp(-2.85j*np.cos(angles-omega*sep*step/2)).mean(axis=1)
        b=np.exp(-2.85j*np.cos(angles+omega*sep*step/2)).mean(axis=1)
        direct=np.linalg.norm(b-a)/np.sqrt(len(phi))
        errors.append(abs(direct-nonlinear_nominal_harmonic(f,step,width,sep,2.85)))
    rng=np.random.default_rng(730)
    x=rng.standard_normal((64,20))+1j*rng.standard_normal((64,20))
    m1=(np.arange(64)%17<13)[:,None]
    m2=np.roll(m1,3,axis=0)
    spec=np.fft.fft2(x)
    a=np.fft.ifft2(spec*m1)
    b=np.fft.ifft2(spec*m2)
    p=abs(np.fft.ifft2(np.fft.fft2(a)*np.fft.fft2(b).conj()))
    assert np.unravel_index(p.argmax(),p.shape)==(0,0)
    assert error_hamming<1e-12 and max(errors)<1e-12
    return {"hamming_closed_form_absolute_error":error_hamming,
            "nonlinear_harmonic_RMS_max_absolute_error":float(max(errors)),
            "global_same_SLC_correlation_integer_peak":[0,0]}


def hamming_delay(t,n):
    def d(x):
        return n*np.sinc(n*x)/np.sinc(x)*np.exp(-1j*np.pi*x)
    h=1/(n-1)
    phase=np.exp(1j*np.pi*n*h)
    return .54*d(t)-.23*(phase*d(t+h)+phase.conjugate()*d(t-h))


def correlation_peak(a,b):
    f=np.fft.fftfreq(a.shape[1])
    cross=np.fft.fft(a,axis=1)*np.fft.fft(b,axis=1).conj()
    size=a.shape[1]
    p=np.argmax(abs(np.fft.ifft(cross,axis=1)),axis=1).astype(float)
    p[p>size//2]-=size
    step=1j*2*np.pi*f
    for _ in range(9):
        q=cross*np.exp(p[:,None]*step)
        q0=q.sum(axis=1)
        q1=(q*step).sum(axis=1)
        q2=(q*step*step).sum(axis=1)
        gradient=(q1*q0.conj()).real
        curvature=(q2*q0.conj()+q1*q1.conj()).real
        p-=np.clip(np.where(curvature<0,gradient/np.minimum(curvature,-1e-200),0),-.15,.15)
    return p


def two_stage(a,b,width):
    shift=correlation_peak(a,b)
    shift=np.round(shift*100)/100
    f=np.fft.fftfreq(a.shape[1])
    moved=np.fft.ifft(np.fft.fft(b,axis=1)*np.exp(-2j*np.pi*shift[:,None]*f),axis=1)
    sl=slice((a.shape[1]-width)//2,(a.shape[1]+width)//2)
    return shift + np.round(correlation_peak(a[:,sl],moved[:,sl])*100)/100


def idealized_coherent_image(g,spot,points,k_bins,offsets,mask,rg_spacing,nb,phi):
    source_tx,source_rx,amp=points
    length=lambda p:(np.linalg.norm(source_tx-p,axis=1)+np.linalg.norm(source_rx-p,axis=1))
    static=length(spot)
    vectors=np.cos(phi)[:,None]*g["rg"]+np.sin(phi)[:,None]*g["az"]
    delta_rg=-np.sum((unit(source_tx-spot)+unit(source_rx-spot))*g["rg"],axis=1)
    samples=np.arange(-64,64)
    # Separate one-dimensional cuts through the centre. Azimuth uses the phase carrier;
    # range preserves the full analytic discrete Hamming frequency sum.
    d=delta_rg[:,None]*samples[None,:]*rg_spacing
    az_spatial=np.exp(2j*np.pi*(samples[:,None]*k_bins[None,:]/nb)).T
    a,b=offsets
    output={}
    delay_zero=float(.54*g["n"]-.46)
    for mm in RADII:
        physical=spot+(mm/1000)*vectors
        delay=length(physical)-static
        carrier=np.exp(-2j*np.pi*g["fc"]/C*delay)
        path=d-delay[:,None]
        frequency_sum=amp[:,None]*np.exp(2j*np.pi*g["fc"]/C*path)
        frequency_sum*=hamming_delay(g["step"]/C*path,g["n"])/delay_zero
        az_fields=mv(az_spatial*frequency_sum[:,64,None],mask)
        rg_fields=mv(frequency_sum,mask)
        az=two_stage(az_fields[a],az_fields[b],24)
        rg=two_stage(rg_fields[a],rg_fields[b],32)
        center_patch=np.einsum("ka,kr->ar",az_spatial[:,52:76],frequency_sum[:,48:80])
        power=float(np.sum(abs(center_patch)**2))
        central=np.abs(np.sum(amp*carrier)/np.sum(amp))**2
        field=mv(frequency_sum[:,64],mask)/mv(amp,mask)
        center_delta=np.linalg.norm(field[b]-field[a])/np.sqrt(len(a))
        output[mm]=(np.column_stack((rg,az)),float(central),power,float(center_delta))
    return output


def focus_rounding(g,rg,az):
    # Separately compare the port's rounded focal path with the physical
    # two-leg delay on the same point, using the actual orbit metadata.
    spot=rg*g["rg"]+az*g["az"]
    squared=np.float32(rg*rg)+np.float32(az*az)
    exact=0.
    candidate=0.
    for origin in (g["tx"],g["rx"]):
        norm=np.linalg.norm(origin,axis=1)
        exact+=np.linalg.norm(origin-spot,axis=1)-norm
        packed=np.asarray([norm,norm*norm,np.sum(origin*g["rg"],axis=1)/norm,
                           np.sum(origin*g["az"],axis=1)/norm],dtype=np.float32)
        numerator=squared-(np.float32(2.)*packed[0])*(az*packed[3]+rg*packed[2])
        candidate+=numerator/(np.sqrt(numerator+packed[1])+packed[0])
    turns=(candidate*np.float32(g["fc"]/C)).astype(float)
    error=turns-exact*g["fc"]/C
    return {"range_path_absolute_error_max_mm":float(np.max(abs(candidate-exact))*1000),
            "carrier_absolute_phase_error_max_rad":float(np.max(abs(error))*2*np.pi)}


def evaluate(root,day,start):
    prefix=f"{day}_{start}_image"
    metadata=(root/"independent_work"/(prefix+"_score.json")).read_bytes()
    image_bytes=(root/"independent_work"/(prefix+".json")).read_bytes()
    report=json.loads(metadata)
    image=json.loads(image_bytes)
    meta=report["location_info"]["meta"]
    geom=geometry_rows(day,start)
    center,east,north=frame(geom)
    az_spacing,rg_spacing=image["spacing_m"]
    dk,mid,lo,hi=bank_geometry(geom,meta,center,east,north,az_spacing)
    mask,sep=meta["mask"],meta["separation"]
    bank=np.arange(mid[0]-sep//2-mask//2,mid[-1]+sep//2+mask//2+1)
    offsets=(mid-sep//2-mask//2-bank[0],mid+sep//2-mask//2-bank[0])
    results=[]
    for index in (0,5,10,15):
        m=report["location_info"]["rows"][index]
        rc=report["location_info"]["positions"][index][7]
        h=m["height"]
        D=h-m["target_m"]
        surface=center+east*m["en"][0]+north*m["en"][1]+geom["up"]*h
        py,pX=image["center"]
        az=np.float32(py)+np.float32(az_spacing)*np.float32(rc[0]-meta["rows"]//2)
        rg=np.float32(pX)+np.float32(rg_spacing)*np.float32(rc[1]-meta["cols"]//2)
        spot=az*geom["az"]+rg*geom["rg"]
        t,theta=phase_trajectory(geom,surface,mid*dk,D)
        j=time_at_bins(geom,spot,bank*dk)
        time=lerp_pvp(geom["t"],j)
        phi=phase_interp(t,theta,time)
        tx,rx,amp=(lerp_pvp(geom[key],j) for key in ("tx","rx","amp"))
        slope_current=np.abs(np.diff(theta)/np.diff(t))/(2*np.pi)
        spot_t=lerp_pvp(geom["t"],time_at_bins(geom,spot,mid*dk))
        dt=float(np.median(abs(np.diff(time))))
        hz=abs(float(np.polyfit(t,theta,1)[0]))/(2*np.pi)
        dkw=dk/dt
        los=unit(tx-spot)+unit(rx-spot)
        grd=np.sum(los*geom["rg"],axis=1)
        along=np.sum(los*geom["az"],axis=1)
        mu=np.hypot(grd,along)*(2*np.pi*geom["fc"]/C)*.01
        signal=np.exp(1j*phi)
        weighted=mv(amp*signal,mask)/mv(amp,mask)
        linear_difference=abs(weighted[offsets[1]]-weighted[offsets[0]])
        cuts=idealized_coherent_image(geom,spot,(tx,rx,amp),bank,offsets,mask,rg_spacing,meta["rows"],phi)
        cases={}
        for radius,(s,carrier_energy,energy,center_delta) in cuts.items():
            static_sub=(s-cuts[0.][0])*[rg_spacing,az_spacing]
            cases[str(int(radius))]={
                "ideal_coherent_carrier_phase_only_energy_at_static_location":carrier_energy,
                "idealized_24x32_isolated_point_power_vs_static":energy/cuts[0.][2],
                "coherent_center_complex_difference_RMS_vs_static_amplitude":center_delta,
                "constant_LOS_uniform_Hz_phase_averaged_coherent_center_difference_RMS":
                    nonlinear_nominal_harmonic(hz,dt,mask,sep,np.median(mu)*radius/10),
                "toy_single_point_cut_rms_shift_mm": (1e3*np.sqrt(np.mean(static_sub**2,axis=0))).tolist(),
                "toy_single_point_cut_vector_RMS_mm":float(1e3*np.sqrt(np.mean(np.sum(static_sub**2,axis=1)))),
                "toy_single_point_cut_unchanged_fraction":float(np.mean((static_sub==0).all(axis=1))),
            }
        results.append(dict(id=m["id"],port_target_height_m=m["target_m"],modeled_surface_height_m=h,
            rc=rc,depth_m=D,physical_surface_and_range_spot_distance_m=float(np.linalg.norm(surface-spot)),
            phase_fit_nominal_hz=hz,phase_local_frequency_hz_quantiles=quantile(slope_current),
            phase_aperture_cycles=float(abs(np.ptp(theta)/(2*np.pi))),
            complex_focus_precision_on_injected_pixel=focus_rounding(geom,rg,az),
            sampled_center_time_minmax_s=[float(t.min()),float(t.max())],
            pulse_time_minmax_s=[float(geom["t"][0]),float(geom["t"][-1])],
            focus_plane_vs_surface_center_times_difference_s_minmax=[float((spot_t-t).min()),float((spot_t-t).max())],
            mask_time_bin_dt_s_quantiles=quantile(abs(np.diff(time))),
            pair_center_separation_s_quantiles=quantile(np.abs(spot_t[1:]-spot_t[:-1])*sep),
            first_lowpass_zero_hz=1/(mask*dt),first_difference_zero_hz=1/(sep*dt),
            pair_center_sample_nyquist_nominal_hz=1/(2*dt*meta["steps"]),
            linear_exact_nominal_harmonic=harmonic_response(time,dt,mask,sep,*offsets,amp,hz),
            linear_actual_nonuniform_template_gain_quantiles=quantile(linear_difference),
            linear_actual_template_expected_vector_RMS_mm={"1":float(np.sqrt(np.mean(linear_difference**2))),
                                                            "10":float(10*np.sqrt(np.mean(linear_difference**2)))},
            linear_frequency_sweep=[harmonic_response(time,dt,mask,sep,*offsets,amp,f) for f in SCAN_HZ],
            main_spatial_wavenumber_slope_cycles_per_m_s=dkw,
            first_sideband_azimuth_offset_m=hz/dkw,
            first_sideband_vs_core_and_support_half_width=[(hz/dkw)/(12*az_spacing),(hz/dkw)/(64*az_spacing)],
            theoretical_J0_first_null_radius_mm=10*ZERO/float(np.median(mu)),
            ten_mm_carrier_phase_index_rad_quantiles=quantile(mu),
            ten_mm_predicted_long_uniform_phase_J0_power=float(j0(np.median(mu))**2),
            one_mm_predicted_long_uniform_phase_J0_power=float(j0(np.median(mu)/10)**2),
            finite_patch_single_point_cuts=cases))
    return {"block":prefix,"frequency_Hz":geom["fc"],"native_frequency_step_Hz":geom["step"],
        "num_frequency_samples":geom["n"],"SC0_Hz":geom["sc0"],
        "transmit_pulse_width_s":geom["pulse_width_s"],
        "one_way_time_s_quantiles":quantile(geom["half_travel_s"]),
        "pvp_block_sha256":geom["pvp_block_sha256"],"pvp_xml_sha256":geom["xml_sha256"],
        "baseline_mapping_metadata_sha256":sha(metadata),"baseline_image_metadata_sha256":sha(image_bytes),
        "input_baseline_mapping":prefix+"_score.json","input_baseline_image_metadata":prefix+".json",
        "SLC_geometry_spacing_m_az_rg":[az_spacing,rg_spacing],
        "native_mask_width_and_separation_bins":[mask,sep],
        "pair_step_bins":meta["steps"],"azimuth_fft_rows":meta["rows"],
        "pairs":len(mid),"common_support_bins":[lo,hi],"active_bank_bins":[int(bank[0]),int(bank[-1])],
        "models":results}


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--verify"]:
        print(json.dumps(verify_formulae(),indent=2))
        raise SystemExit
    data=[evaluate(ROOT,day,start) for day,start in BLOCKS]
    print(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))
