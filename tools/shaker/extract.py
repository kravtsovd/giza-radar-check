"""Apply the archived Umbra angular clock and adjacent shift estimator to the five fixed shaker candidates."""
# keep the actual support mask. Collection time is longer than the usable PFA aperture.
from fetch import HERE, read, sha, check, dump, meta
import argparse, sys, time
from pathlib import Path
import numpy as np
from scipy import fft, signal

def verify_lock(folder):
    for line in (HERE/'protocol.sha256').read_text().splitlines():
        expected,name=line.split()
        assert sha((HERE/name).read_bytes())==expected
    source=read(HERE/'sources.json')
    for name,h in source['replay_code'].items():
        assert sha((folder/name).read_bytes())==h
    return source

def source_files(folder,row):
    i=row['test']
    v=read(folder/f't{i}.json')
    p=folder/f't{i}.npy'
    assert sha(p.read_bytes())==v['chip_sha256']
    a=np.load(p,allow_pickle=False)
    xml=(folder/f't{i}.xml').read_bytes()
    assert sha(xml)==row['xml_sha256']
    z=meta(xml)
    check(a,row,np.array(v['origin']))
    return a.T.copy(),z,v

def phase_lines(img,pts,z):
    # This uses the original candidate pixel. An even patch around it needs a different index (+1).
    az,rg=pts.T
    d=img[az[:,None]+np.arange(-64,65),rg[:,None]]
    window=signal.windows.tukey(129,.33)
    sp=np.fft.fftshift(np.fft.fft(np.fft.ifftshift(d*window,axes=1),axis=1),axes=1)
    k=np.fft.fftshift(np.fft.fftfreq(129,z['Grid/Col/SS']))
    times=np.linspace(z['ImageFormation/TStartProc'],z['ImageFormation/TEndProc'],10001)
    kc=z['Grid/Row/KCtr']
    kt=kc*np.tan(np.polynomial.polynomial.polyval(times,z['pfa']))
    if kt[0]>kt[-1]:kt,times=kt[::-1],times[::-1]
    assert np.all(np.diff(kt)>0)
    x=max(min(kt),z['PFA/Kaz1'])
    y=min(max(kt),z['PFA/Kaz2'])
    keep=(k>x+.035*(y-x))&(k<y-.035*(y-x))
    t=np.interp(k[keep],kt,times)
    idx=np.argsort(t)
    return t[idx],np.unwrap(np.angle(sp[:,keep][:,idx].T),axis=0)*1000/(2*np.pi*kc)

def observe(folder,row,measure):
    trial=row['test']
    img,z,v=source_files(folder,row)
    size=np.array(img.shape)
    spacing=np.array([z['Grid/Col/SS'],z['Grid/Row/SS']])
    base=np.array(row['candidate_row_col'][::-1])-np.array(v['origin'][::-1])
    shifts=np.vstack(([0.,0.],measure.geo.ring((8.,16.,24.,32.),8),measure.geo.ring((48.,),32)))
    pixels=np.floor(base+shifts/spacing).astype(int)
    assert len(np.unique(pixels,axis=0))==65
    assert np.min(np.minimum(pixels+1,size-(pixels+1)))>=80
    az,rg=(pixels+1).T
    def patches(h,w):
        return az[:,None,None]+np.arange(-h,h)[None,:,None],rg[:,None,None]+np.arange(-w,w)[None,None,:]
    coarse=patches(64,64)
    fine=patches(12,16)
    direct_time,direct_mm=phase_lines(img,pixels,z)
    t0,t1=z['ImageFormation/TStartProc'],z['ImageFormation/TEndProc']
    T=t1-t0
    taper=signal.windows.tukey(size[0],.075)[:,None]*signal.windows.tukey(size[1],.12)[None,:]
    sp=fft.fft2(img*taper.astype('f'),workers=1)
    ka=z['Grid/Col/KCtr']+fft.fftfreq(size[0],spacing[0])[:,None]
    kr=z['Grid/Row/KCtr']+fft.fftfreq(size[1],spacing[1])[None,:]
    keep=(ka>=z['PFA/Kaz1'])&(ka<=z['PFA/Kaz2'])&(kr>=z['PFA/Krg1'])&(kr<=z['PFA/Krg2'])
    sampled=np.linspace(t0,t1,4097)
    angles=np.polynomial.polynomial.polyval(sampled,z['pfa'])
    if angles[0]>angles[-1]:angles,sampled=angles[::-1],sampled[::-1]
    assert np.all(np.diff(angles)>0)
    tau=np.interp(np.arctan2(ka,kr),angles,sampled,left=np.nan,right=np.nan)
    keep &= np.isfinite(tau)
    times=t0+np.linspace(.25,.75,193)*T
    prev=None
    out=[]
    val=[]
    for t in times:
        rel=(tau-t)/(.25*T)
        weight=np.where(keep&(abs(rel)<=1),.54+.46*np.cos(np.pi*rel),0).astype('f')
        look=fft.ifft2(sp*weight,workers=1)
        val.append(look[tuple(pixels.T)])
        state=fft.fft2(look[coarse],axes=(1,2),workers=1),look[fine]
        if prev is not None:out.append(measure.pair(prev,look,state[0],fine))
        prev=state
    shift,q,offset,phase=map(np.asarray,zip(*out))
    assert np.isfinite(shift).all() and np.isfinite(q).all()
    output=folder/f'shaker{trial}.npz'
    np.savez_compressed(output,spacing=spacing,shifts_m=shifts,pixels=pixels,span=T,
        source_sha=v['chip_sha256'],interpolated_times=times,adjacent_times=(times[1:]+times[:-1])/2,
        registration_shift=shift,registration_integer=offset,registration_phase=phase,registration_quality=q,
        data_pixel=img[tuple(pixels.T)],central_look_values=np.array(val),median_power=np.median(abs(img[fine])**2,axis=(1,2)),
        direct_time=direct_time,direct_mm=direct_mm,reference_kc=z['Grid/Row/KCtr'],
        tau_range_on_support=[tau[keep].min(),tau[keep].max()],power_retained=(abs(sp[keep])**2).sum(dtype=float)/(abs(sp)**2).sum(dtype=float))
    answer=dict(path=output.name,sha256=sha(output.read_bytes()),source=v,processor_sha256=sha(Path(__file__).read_bytes()),
        protocol_lock_sha256=sha((HERE/'protocol.sha256').read_bytes()),test=trial,
        target_rc=row['candidate_row_col'],support=(t0,t1),median_quality=np.median(q),peak_abs_coarse=int(abs(offset).max()))
    dump(folder/f'shaker{trial}.json',answer)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--replay',type=Path,default=HERE.parent/'replay')
    p.add_argument('--tests',type=int,nargs='+',default=[2,3,5,8,9])
    a=p.parse_args()
    src=verify_lock(a.replay)
    sys.path.insert(0,str(a.replay.resolve()))
    import measure
    for row in src['scenes']:
        if row['test'] in a.tests:
            t=time.monotonic()
            observe(a.folder,row,measure)
            print('Recovered',row['test'],round(time.monotonic()-t,1),'seconds',flush=True)

