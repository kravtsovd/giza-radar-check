"""Test a geometrical rotation signature in public wind farm records. Design and inputs:
https://github.com/kravtsovd/giza-radar-check/issues/30 and rotor_plan.txt
Distances in m. Time in relative seconds. Three rotating spokes give a third angular moment.
"""
# a phase prediction needs one continuous pulse clock across the training and test halves.
import json,hashlib,sys,time
import numpy as np
from scipy import fft
from pathlib import Path
from argparse import ArgumentParser
from functools import lru_cache
from xml.etree import ElementTree as ET
from rotor_fetch import N,FIRST,URL,EXPECTED

HERE=Path(__file__).resolve().parent
PLAN=HERE/'rotor_plan.txt'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(PLAN)=='caa63840153ae9108beb49086f33f27e405d58a66fc76f7401624b209bb03b33'
def save(path,x):
    t=path.with_suffix('.writing')
    t.write_text(json.dumps(x,allow_nan=False,indent=1)+'\n')
    t.replace(path)
ROWS=249857
COLS=25601
HALF=COLS//2
BLOCK=128
GROUPS=ROWS//BLOCK
SPEEDS=np.arange(96,295)*.05
CENTERS=np.array([0,-160,-80,80,160],dtype=float)
LOCAL=np.arange(-12,13,2,dtype=float)
SHIFTS=(CENTERS[:,None]+LOCAL).ravel()
C=299792458.
FC=9649988153.25
DF=23437.5
F0=9349999872.0
FREF=F0+HALF*DF
NFFT=51200
D=C/(2*NFFT*DF)
STEP=4
GRID=np.arange(-441,442)
X=GRID*STEP*D
W=2*np.pi*10/60
OMEGA=2*np.pi/60
PITCH=3
BASES=[{"label":"WT1","rivm":1106,"lat":51.86633234608552,"lon":4.275030468218315},{"label":"WT2","rivm":1105,"lat":51.86612471149301,"lon":4.270440302218842},{"label":"WT3","rivm":1108,"lat":51.86696420588157,"lon":4.2620262919345},{"label":"WT4","rivm":1110,"lat":51.86859249830391,"lon":4.2569559915556185},{"label":"WT5","rivm":1115,"lat":51.87085159835233,"lon":4.250543348127282},{"label":"WT6","rivm":1116,"lat":51.87285812559355,"lon":4.244800549254168},{"label":"WT7","rivm":1117,"lat":51.875263330934565,"lon":4.239567261171818},{"label":"WT8","rivm":1119,"lat":51.87888572037463,"lon":4.2366791381628275}]
ALT=46.68+99.
def positions():
    lat=np.deg2rad(np.array([p['lat'] for p in BASES]))
    lon=np.deg2rad(np.array([p['lon'] for p in BASES]))
    f=1/298.257223563
    b=6378137./np.sqrt(1-f*(2-f)*np.sin(lat)**2)
    return np.stack([(b+ALT)*np.cos(lat)*np.cos(lon),(b+ALT)*np.cos(lat)*np.sin(lon),
                     (b*(1-f)**2+ALT)*np.sin(lat)],axis=1)
def meta(path):
    with path.open('rb') as f:
        b=f.read(12352)
    xml=ET.fromstring(b[1024:1024+11309])
    for x in xml.iter():x.tag=x.tag.split('}')[-1]
    assert xml.findtext('CollectionID/Parameter')=='72aaa515-51c3-4322-8c42-fa882321e4a5'
    assert int(xml.findtext('Global/SGN'))==1 and xml.findtext('Data/SignalArrayFormat')=='CI4'
    assert int(xml.findtext('Data/Channel/NumVectors'))==ROWS and int(xml.findtext('Data/Channel/NumSamples'))==COLS
    assert all(int(xml.findtext('PVP/'+k+'/Offset'))==v for k,v in {
        'TxTime':0,'TxPos':1,'RcvPos':8,'SRPPos':14,'AmpSF':17,'FX1':21,'FX2':22,'SC0':31,'SCSS':32,'SIGNAL':33}.items())
    assert xml.findtext('PVP/AddedPVP/Name')=='RefTime' and int(xml.findtext('PVP/AddedPVP/Offset'))==34
    assert float(xml.findtext('Channel/Parameters/FxC'))==FC
    p=np.memmap(path,mode='r',offset=12352,dtype='>f8',shape=(ROWS,35))
    assert np.all(p[:,33].view('>i8')==1) and np.all(np.diff(p[:,34])>0)
    assert np.all(p[:,31]==F0) and np.all(p[:,32]==DF)
    assert np.ptp(p[:,21])==0 and np.ptp(p[:,22])==0 and np.all(p[:,17]>0)
    mid=p[:GROUPS*BLOCK,34].reshape(-1,BLOCK)
    t=mid.mean(axis=1)
    dt=(mid[:,-1]-mid[:,0])/(BLOCK-1)
    slop=np.abs(mid-mid[:,0,None]-dt[:,None]*np.arange(BLOCK))
    details=dict(product=URL,phase_origin=xml.findtext('Global/Timeline/CollectionStart'),
        time_variable='PVP RefTime, relative only',dwell_s=float(p[-1,34]-p[0,34]),n_rows=ROWS,
        bands_hz=[float(p[0,21]),float(p[0,22])],valid=ROWS,group_size=BLOCK,
        complete_groups=len(t),unused_end_rows=ROWS%BLOCK,seconds=[float(t[0]),float(t[-1])],
        max_within_group_clock_deviation_s=float(slop.max()),direct_groups=int(sum(slop.max(axis=1)>1.e-10)),fft_bins_hz=[float(v) for v in (1/(BLOCK*dt.max()),1/(BLOCK*dt.min()))],
        interval_m=float(STEP*D),frequency_origin_hz=FREF,
        bases=BASES,hub_hae=ALT,design_sha256=sha(PLAN),code_sha256=sha(Path(__file__)))
    return p,t,dt,details
def paths(p,xyz):
    # Delay difference in metres, counting both legs of the propagation path.
    dx=np.zeros((len(p),len(xyz)))
    for j in (1,8):
        u=p[:,j:j+3]
        dx+=np.linalg.norm(u[:,None]-xyz,axis=2)-np.linalg.norm(u-p[:,14:17],axis=1)[:,None]
    return dx
def range_weights(p):
    rf=F0+DF*np.arange(COLS)
    z=(rf-FC)/(.5*(p[0,22]-p[0,21]))
    win=.5*(1+np.cos(np.pi*np.clip(z,-1.,1.)))
    return np.float32(win/win.sum())

# interpolate the complex envelope only. The exact RF origin is restored at every fitted hub.
def range_fft(raw,win):
    z=np.zeros((len(raw),NFFT),np.complex64)
    z[:,0:HALF+1].real=raw[:,HALF:,0]
    z[:,0:HALF+1].imag=raw[:,HALF:,1]
    z[:,-HALF:].real=raw[:,:HALF,0]
    z[:,-HALF:].imag=raw[:,:HALF,1]
    z[:,0:HALF+1]*=win[HALF:]
    z[:,-HALF:]*=win[:HALF]
    return fft.ifft(z,axis=1,norm='forward',overwrite_x=True,workers=1)
def tap_weights(u):
    k=np.floor(u).astype(np.int32)
    nodes=range(-3,5)
    for i in nodes:
        w=np.ones_like(u)
        for j in nodes:
            if i!=j:w*=(u-k-j)/(i-j)
        yield k+i,w.astype('f')
def dechirp(z,delay,amp):
    # (hub,pulse,range). A relative phase constant across slow time drops out in power.
    nz,nh=delay.shape
    assert abs(delay).max()/2+abs(X).max()+4 < C/(4*DF)
    row=np.arange(nz)[None,:]
    out=np.zeros((nh,nz,len(GRID)),np.complex64)
    origin=delay.T/(2*D)
    # The padded range point list has a fixed integer stride. Extract each eight-tap combination in contiguous batches.
    for k,w in tap_weights(origin):
        xx=k[:,:,None]+(STEP*GRID)[None,None,:]
        out+=z[row[:,:,None],xx]*w[:,:,None]
    out*=np.complex64(np.exp((2j*np.pi*FREF/C)*delay.T)*amp[None,:])[:,:,None]
    return out
def power(c,when,dt):
    # Keep the nonuniform groups. Use the direct Fourier sum there, never replace a gap by a fictitious pulse.
    residual=when-when[0]-np.arange(BLOCK)*dt
    v=c*np.hanning(BLOCK).astype('f')[None,:,None]
    if abs(residual).max()>1e-10:
        m=np.exp((-2j*np.pi)*np.outer(np.fft.fftfreq(BLOCK,dt),when-when[0])).astype('c8')
        from scipy.linalg.blas import cgemm
        z=np.stack([cgemm(1.,m,item) for item in v])
    else:
        z=fft.fft(v,axis=1,overwrite_x=True,workers=1)
    return np.float32(z.real*z.real+z.imag*z.imag)
def excess(a):
    x=10*np.log10(np.maximum(a,np.float32(1e-30)))
    x-=np.median(x,axis=1,keepdims=True)
    x-=np.median(x,axis=2,keepdims=True)
    return np.clip(x-6.,0,24.)

@lru_cache(maxsize=1)
def kernels(bin_hz):
    # Quantize the Doppler-bin spacing to 0.01 Hz. Check the effect against the unquantized kernel at selected groups.
    freq=np.fft.fftfreq(BLOCK)*BLOCK*bin_hz
    y=freq*C/(2*FC*W)
    kr=np.flatnonzero((abs(freq)>=200)&(abs(y)<=45))
    centers=np.rint(SHIFTS/(STEP*D)).astype(int)
    ix=centers[:,None]+np.arange(-91,92)[None,:]+len(GRID)//2
    assert ix.min()>=0 and ix.max()<len(GRID)
    angle=(X[ix]-SHIFTS[:,None])[:,None,:]+1j*y[kr][None,:,None]
    r=abs(angle)
    angle/=np.maximum(r,.01)
    mask=(r>=6)&(r<=45)
    a=angle**3
    t=np.stack([a.real,a.imag,(a*a).real,(a*a).imag],axis=-1)*mask[:,:,:,None]
    return kr,ix,(t/mask.sum(axis=(1,2))[:,None,None,None]).astype('f').reshape(len(ix),-1,4)
def moments(sm,bin_hz):
    ki,ix,k=kernels(bin_hz)
    q=np.ascontiguousarray(sm[:,ki,:])
    raw=np.empty((len(sm),len(k),4),dtype='f')
    for j,b in enumerate(ix[:,0]):
        vals=q[:,:,b:b+ix.shape[1]]
        raw[:,j,:]=np.einsum('ijk,jkl->il',vals,k[j].reshape(len(ki),-1,4),optimize=False)
    return (raw[:,:,::2]+1j*raw[:,:,1::2]).reshape(len(sm),len(CENTERS),len(LOCAL),2)

# select one candidate using only the early data. Never turn the held amplitude or phase to match.
def normcols(y):
    x=y-y.mean(axis=0,keepdims=True)
    norm=np.linalg.norm(x,axis=0)
    return x/np.where(norm>1e-12,norm,np.inf)[None,:]
def score(t,values,harmonic=3):
    assert len(t)%2==0 and len(t)==len(values)
    data=values.reshape(len(t),-1).astype('c16')
    assert np.isfinite(data).all()
    y=np.exp(1j*OMEGA*harmonic*t[:,None]*SPEEDS[None,:])
    fit,held=map(normcols,np.split(y,2))
    a,b=map(normcols,np.split(data,2))
    from scipy.linalg.blas import zgemm
    left=tuple(zgemm(1.,fit,a,trans_a=k) for k in (2,1))
    right=tuple(zgemm(1.,held,b,trans_a=k) for k in (2,1))
    assert all(np.isfinite(u).all() and abs(u).max()<1.000001 for u in (*left,*right))
    def region(i,j,s=0):
        k=(i*len(CENTERS)+j)*len(LOCAL)
        grid=left[s][:,k:k+len(LOCAL)]
        r,m=np.unravel_index(abs(grid).argmax(),grid.shape)
        phase=np.angle(grid[r,m])
        test=right[s][r,k+m]*np.exp(-1j*phase)
        return dict(center_m=float(CENTERS[j]),delta_m=float(LOCAL[m]),rpm=float(SPEEDS[r]),train=float(abs(grid[r,m])),
                    phase_train_deg=float(np.degrees(phase)),test=float(test.real),
                    test_correlation=float(abs(test)),phase_error_deg=float(np.degrees(np.angle(test))))
    rows=[]
    for i in range(values.shape[1]):
        loc=region(i,0)
        others=[region(i,j) for j in range(1,len(CENTERS))]
        rev=region(i,0,1)
        gates=[loc['train']>=.2,loc['test']>=.15,abs(loc['phase_error_deg'])<=45,
               all(loc['test']>v['test'] for v in others),loc['test']>rev['test']]
        name=BASES[i]['label'] if len(values[0])==8 else ['ideal 9.35 rpm','fixed pattern'][i]
        rows.append(dict(name=name,target=loc,controls=others,reverse=rev,gates=gates,passed=all(gates)))
    return dict(harmonic=harmonic,passed=sum(q['passed'] for q in rows),rows=rows)
def self_test(t,dt):
    # Smooth three-spoke powers at the actual Doppler ticks. The second object has a fixed orientation.
    r=np.arange(8.,39.,2.)
    u=np.array([9.35,0.])
    a=t[:,None,None]*u[None,:,None]*OMEGA+.48+np.arange(3)[None,None,:]*2*np.pi/3
    xt=r[None,None,None,:]*np.cos(a[:,:,:,None])
    yt=(u[None,:,None,None]/10.)*np.sin(a[:,:,:,None])*r[None,None,None,:]
    # Include constant nonzero rates in the fixed pattern. Its orientation is invariant.
    yt[:,1]=np.sin(a[:,1,:,None])*r
    v=np.empty((len(t),2,len(CENTERS),len(LOCAL),2),dtype='c8')
    for i in range(len(t)):
        hz=1/(BLOCK*dt[i])
        xj=np.rint(xt[i]/(STEP*D)).astype(int)+len(X)//2
        yj=np.rint(yt[i]*W*2*FC/(C*hz)).astype(int)%BLOCK
        q=np.zeros((2,BLOCK,len(X)),dtype='f')+1
        q[np.arange(2)[:,None,None],yj,xj]=1000
        v[i]=moments(excess(q),round(hz,2))
    seen=score(t,v[:,:,:,:,0])
    assert [k['passed'] for k in seen['rows']]==[True,False]
    assert abs(seen['rows'][0]['target']['rpm']-9.35)<.051
    return seen
def check_interp(win):
    probes=[]
    # Independent direct frequency-domain sum at selected noninteger slant ranges.
    for u in (0.07,.2,.33,.5):
        pos=(np.arange(8)-4+u)*2*D
        raw=np.zeros((1,COLS,2),np.float32)
        raw[:,:,0]=1.
        raw[:,:,1]=0.
        q=range_fft(raw,win)
        shifted=dechirp(q,pos[None,:],np.ones(1))[:,0,len(X)//2]
        direct=np.sum(np.exp((2j*np.pi/C)*np.outer(pos,F0+np.arange(COLS)*DF))*win,axis=1)
        probes.append(float(np.max(abs(shifted-direct))))
    return probes
def flatcheck(x):
    return dict(n=len(x),median=float(np.median(x)),peak=float(max(x)))
def first_run(folder,out):
    m=folder/URL.split('/')[-1]
    if not m.exists():m=m.with_suffix('.partial')
    p,t,dt,info=meta(m)
    info['envelope_check']=check_interp(range_weights(p))
    info['self_test']=self_test(t,dt)
    print(info['self_test']['rows'][0]['target'])
    print(info['self_test']['rows'][1]['target'])
    print(info['envelope_check'])
    save(out,info)

def doublecheck(p,z,win,dx,signal,dt,a,bin_hz,q):
    # Direct summation at non-integer delays on selected raw rows, including pulse gaps and off-centre ranges.
    col_rf=F0+np.arange(COLS)*DF
    sx=[]
    for i in [0,63,127]:
        u=(z[i,:,0].astype('d')+1j*z[i,:,1])*win*p[i,17]
        for h in [0,3,7]:
            j=np.array([32,211,332,442,574,641,866])
            delay=dx[i,h]+2*X[j]
            val=np.sum(np.exp((2j*np.pi/C)*delay[:,None]*col_rf)*u,axis=1)
            val*=np.exp((-4j*np.pi*FREF/C)*X[j])
            sx.append((val,signal[h,i,j]))
    ref,pick=np.array(sx).transpose(1,0,2)
    rel=float(np.linalg.norm(pick-ref)/np.linalg.norm(ref))
    yr=0.
    for h in [0,4,7]:
        for k in [0,8,44,77,124]:
            f=np.fft.fftfreq(BLOCK,dt)[k]
            w=np.exp((-2j*np.pi*f)*(p[:,34]-p[0,34]))*np.hanning(BLOCK)
            row=abs(np.sum(signal[h]*w[:,None],axis=0))**2
            yr=max(yr,float(np.linalg.norm(row-a[h,k])/np.linalg.norm(row)))
    exact=moments(q,bin_hz)
    test=moments(q,round(bin_hz,2))
    err=float(np.linalg.norm(exact-test)/np.linalg.norm(exact))
    assert rel<.003 and yr<.0001 and np.isfinite(err),(rel,yr,err)
    return dict(range_relative=rel,doppler_relative=yr,round_relative=err)
def extract(folder,out):
    path=folder/URL.split('/')[-1]
    stamp=json.loads((folder/'rotor_receipt.json').read_bytes())
    assert path.stat().st_size==N==stamp['bytes'] and stamp['etag']==EXPECTED
    pos=positions()
    p,t,dt,info=meta(path)
    info['object']=stamp
    controls=json.loads((out/'rotor_self.json').read_bytes())
    assert controls['code_sha256']==info['code_sha256'] and controls['self_test']['passed']==1
    info['self_sha256']=sha(out/'rotor_self.json')
    w=range_weights(p)
    probes=[0,479,976,1312,1893,1951]
    info['settings']=dict(range_samples=len(GRID),grid_first_m=X[0],step_m=STEP*D,
        shifts_m=SHIFTS.tolist(),operator='Positive range transform, 8 taps. Spectrum of consecutive pulse groups, actual time for nonuniform samples. Bin spacing rounded to .01 Hz for the third and sixth moments.',
        normalized_taper_extremes=[float(v) for v in (w.min(),w.max())],checked_groups=probes)
    raw=np.memmap(path,mode='r',dtype='>i2',offset=FIRST,shape=(ROWS,COLS,2))
    desc=out/'rotor_process.json'
    if desc.exists():
        prior=json.loads(desc.read_bytes())
        for k,v in info.items():
            assert v==prior[k],k
        info=prior
    else:
        info.update(completed=0,checks=[])
        save(desc,info)
    start=info['completed']
    dest=out/'rotor_moments.npy'
    x=np.lib.format.open_memmap(dest,mode='r+' if start else 'w+',dtype='c8',
                               shape=(GROUPS,8,len(CENTERS),len(LOCAL),2))
    start_clock=time.time()
    for j in range(start,GROUPS):
        ix=slice(j*BLOCK,j*BLOCK+BLOCK)
        pp=p[ix]
        dx=paths(pp,pos)
        z=range_fft(raw[ix],w)
        sig=dechirp(z,dx,pp[:,17])
        del z
        m=power(sig,pp[:,34],dt[j])
        y=excess(m)
        hz=1./(dt[j]*BLOCK)
        x[j]=moments(y,round(hz,2))
        assert np.isfinite(x[j]).all()
        if j in probes:
            info['checks'].append(dict(index=j,**doublecheck(pp,raw[ix],w,dx,sig,dt[j],m,hz,y)))
        if j==start or (j+1)%32==0 or j==GROUPS-1:
            x.flush()
            info['completed']=j+1
            save(desc,info)
            print('groups',j+1,GROUPS,round(time.time()-start_clock,2),flush=True)
    assert len(info['checks'])==len(probes)
    segment=out/'rotor_time.npy'
    np.save(segment,t,allow_pickle=False)
    info['time_sha256']=sha(segment)
    info['moments_sha256']=sha(dest)
    save(desc,info)
def results(out):
    note=out/'rotor_process.json'
    lock=json.loads(note.read_bytes())
    assert lock['completed']==GROUPS and lock['code_sha256']==sha(Path(__file__))
    x,t=[out/('rotor_'+k+'.npy') for k in ['moments','time']]
    assert sha(t)==lock['time_sha256'] and sha(x)==lock['moments_sha256']
    values=np.load(x,allow_pickle=False)
    clock=np.load(t,allow_pickle=False)
    primary=score(clock,values[:,:,:,:,0],3)
    other=score(clock,values[:,:,:,:,1],6)
    outcome=dict(setup_sha256=sha(note),primary=primary,diagnostic=other,
                 passed=primary['passed']>=3,speeds_rpm=SPEEDS.tolist())
    for z in [primary,other]:
        print(z['harmonic'],z['passed'])
        for a in z['rows']:
            u=a['target']
            print(a['name'],u['delta_m'],*[round(u[k],4) for k in ('rpm','train','test','phase_error_deg')],
                  round(max(h['test'] for h in a['controls']),4),round(a['reverse']['test'],4),a['passed'])
    save(out/'rotor_result.json',outcome)
if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('step',choices=['ideal','extract','results'])
    cli.add_argument('folder',type=Path)
    cli.add_argument('work',type=Path)
    args=cli.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    if args.step=='ideal':first_run(args.folder,args.work/'rotor_self.json')
    elif args.step=='extract':extract(args.folder,args.work)
    else:results(args.work)

