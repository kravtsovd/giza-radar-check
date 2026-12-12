"""Backproject the north edge of Khufu's west face from the two October tiles.

Methods after P. Canini, PASSO2_CATENA section 23, and the open bp.py,
passo2s_facce.py and passo2zd_cheope.py in input.json. Independent paired
implementation. The original derived arrays stay with their data owner.
"""
from __future__ import annotations
from argparse import ArgumentParser
from pathlib import Path
import subprocess, tempfile, hashlib, ctypes as ct, json, math, time
import numpy as np
from scipy import fft

HERE=Path(__file__).resolve().parent
C=299792458.
NS=29160
RATE=600e6
FC=9.3e9+RATE*(NS-1)/(2*NS)
UM=C/FC/(4*math.pi)*1e6

def read(filename):
    return json.loads(Path(filename).read_bytes())

def sha(file):
    with Path(file).open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()

def save(dst,d):
    dst.write_text(json.dumps(d,indent=1,allow_nan=False)+'\n')

def check_inputs(folder,meta):
    desc=read(HERE/'input.json')
    plan=read(HERE/'calibration-plan.json')
    assert sha(HERE/'calibration-plan.json')=='53066f1e7ae0c4c69c1545925991e136c49d5f3a3271f403eacaa2a49aa28355'
    assert sha(HERE/'input.json')==plan['inputs']
    for k,m in desc['derived'].items():
        f=folder/k
        if f.stat().st_size!=m['size'] or sha(f)!=m['sha256']:raise ValueError('Different intermediate '+k)
    assert sha(meta)==desc['public']['CAPELLA_C13_EXTENDED.json']['sha256']

def kernel(folder):
    # use one CPU core and reuse each path calculation for measured and synthetic tiles.
    name=Path(folder)/'native.so'
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared',str(HERE/'blocks.cpp'),'-o',str(name)],check=True)
    lib=ct.CDLL(str(name))
    dc=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    fc=np.ctypeslib.ndpointer(dtype=np.complex64,flags='C_CONTIGUOUS')
    lib.edges.argtypes=[ct.c_int,ct.c_int,dc,dc,dc];lib.edges.restype=None
    lib.sum_pair.argtypes=[ct.c_int]*4+[ct.c_double]*2+[dc]*2+[fc]*3
    lib.sum_pair.restype=ct.c_int
    return lib

def local():
    lat,lon=np.radians([29.97917982496438,31.134204028499084])
    u,v,w,t=np.cos(lat),np.sin(lat),np.cos(lon),np.sin(lon)
    f=1/298.257223563
    a=f*(2-f)
    n=6378137/math.sqrt(1-a*v*v)
    return np.array([(n+75)*u*w,(n+75)*u*t,(n*(1-a)+75)*v]),np.array([[-t,w,0.],[-v*w,-v*t,u],[u*w,u*t,v]])

def grid(folder,meta):
    with np.load(folder/'maschere_cheope_ovest.npz',allow_pickle=False) as z:
        ix=np.where(z['reg']>0)
        idn=z['reg'][ix]
    assert len(idn)==48204 and np.sum(idn>=5)==24102
    base=read(folder/'faccia_ovL_r0p00.json')
    rows,cols=ix[0]+base['riga0'],ix[1]+base['colonna0']
    g=read(meta)['collect']['image']['image_geometry']
    point=np.array(g['scene_reference_point_ecef'])
    origin,basis=local()
    a,b=g['scene_reference_point_row_col']
    offsets=(rows-b)[:,None]*g['col_sample_spacing']*np.asarray(g['col_direction'])
    offsets+=(cols-a)[:,None]*g['row_sample_spacing']*np.asarray(g['row_direction'])
    ray=np.asarray(g['slant_plane_normal'])
    scale=146.6/(230.35/2)
    normal=np.array([-scale,0.,1.])/np.hypot(scale,1.)@basis
    dist=146.6/np.hypot(scale,1.)
    travel=(dist-np.einsum('ij,j->i',point+offsets-origin,normal))/(ray@normal)
    xyz=point+offsets+travel[:,None]*ray
    slant=np.einsum('ij,kj->ik',xyz-point,np.array([g['col_direction'],g['row_direction']]))
    slant=slant[:,1]/g['row_sample_spacing']+a
    with np.load(folder/'faccia_ovL_r0p00.npz',allow_pickle=False) as z:
        img=z['img'][ix]
        error=np.max(np.abs(z['enu'][ix]-np.einsum('ij,kj->ik',xyz-origin,basis)))
        assert error<.0001,error
    return xyz,idn,slant,img,float(error)

def orbit(folder):
    z=np.load(folder/'pvp_1004_raw.npy',mmap_mode='r',allow_pickle=False)
    lay={v[0]:v[1] for v in read(folder/'pvp_1004_layout.json')['fields']}
    def get(k,j=0):
        start=8*(lay[k]+j)
        return np.ascontiguousarray(z[:,start:start+8]).view('>f8').ravel().astype(float)
    times=np.load(folder/'tile_1004_tempi.npy',allow_pickle=False)[:,1]
    assert times.shape==(32865,) and np.all(np.diff(times)>0)
    stamp=(get('TxTime')+get('RcvTime'))/2
    assert np.all(np.diff(stamp)>0) and abs(get('SCSS')[0]*NS/RATE-1)<1.e-12
    center,basis=local()
    arr=[np.column_stack([np.interp(times,stamp,get(k,j)) for j in range(3)]) for k in ['TxPos','RcvPos']]
    base=np.linalg.norm(arr[0]-center,axis=1)+np.linalg.norm(arr[1]-center,axis=1)
    radial=np.gradient(base/2,times)
    normal=(arr[0]+arr[1])/2-center
    normal/=np.linalg.norm(normal,axis=1)[:,None]
    az=np.array([-.6209639,.7838392,.0000240])@basis
    q=29.*(2*FC/C*.04213720695*(np.einsum('ij,j->i',normal,az)))**2
    atmosphere=1.8615e-8*np.sin(np.deg2rad(51.421))/(np.einsum('ij,j->i',normal,basis[2]))
    coupling=np.median(get('aFRR1'))*radial
    return np.ascontiguousarray(np.column_stack([*arr,base,atmosphere,coupling,q])),times

def sample(tile,lo,hi,rows):
    size=hi-lo
    cycles=np.arange(lo-1024,hi-1024)*(NS-1)/(2*NS)
    src=np.exp(2j*np.pi*(cycles-np.rint(cycles))).astype(np.complex64)*tile[rows,lo:hi]
    # Even interpolation window, shifted to baseband before symmetric zero padding.
    window=fft.ifft(fft.ifftshift(src,axes=1),axis=1,workers=1)
    n=size//2
    block=np.zeros((len(window),size*8),dtype=np.complex64)
    block[:,:n]=window[:,:n]
    block[:,-n:]=window[:,-n:]
    return np.ascontiguousarray(fft.fftshift(fft.fft(block,axis=1,workers=1,overwrite_x=True),axes=1)*8)

def recover(folder,meta,dst,lib):
    check_inputs(folder,meta)
    xyz,regions,slant,img,error=grid(folder,meta)
    geo,t=orbit(folder)
    info=read(folder/'finto_cheope_ovest.json')['regioni']['corpo']
    gain=complex(info['g_re'],info['g_im'])
    assert info['rho']>=.95
    sources=[np.load(folder/name,mmap_mode='r',allow_pickle=False) for name in ('tile_1004_cheope.npy','finto_cheope_ovest.npy')]
    assert all(x.shape==(len(t),2048) and x.dtype==np.complex64 for x in sources)
    n=len(t)//16
    active=regions>=5
    ids=np.flatnonzero(active)
    full=np.full((n,len(ids),2),np.nan+1j*np.nan,np.complex64)
    ranges=[]
    begin=time.monotonic()
    delta=(geo[:,7]+geo[:,8])*RATE
    for k,part in enumerate(np.array_split(np.argsort(slant,kind='stable'),48)):
        group=part[active[part]]
        if not len(group):continue
        limit=np.zeros(2)
        lib.edges(len(part),len(geo),np.ascontiguousarray(xyz[part]),geo,limit)
        lo=math.floor(limit[0]*RATE+delta.min())+1024-24
        hi=math.ceil(limit[1]*RATE+delta.max())+1024+24
        hi+=(hi-lo)%2
        assert 0<=lo<hi<=2048
        pts=np.ascontiguousarray(xyz[group])
        rg=np.searchsorted(ids,group)
        for a in range(0,n,64):
            b=min(a+64,n)
            rows=slice(16*a,16*b)
            data=[sample(x,lo,hi,rows) for x in sources]
            s=np.zeros((b-a,len(group),2),np.complex64)
            status=lib.sum_pair(len(group),(b-a)*16,(hi-lo)*8,lo-1024,RATE,FC,pts,geo[rows],*data,s)
            if status:raise ValueError('Outside range window')
            full[a:b,rg,:]=s/len(t)
        ranges.append([k,len(group),lo,hi])
        print('group',ranges[-1],round(time.monotonic()-begin,1),flush=True)
    assert np.isfinite(full).all()
    full[:,:,1]/=np.complex64(gain)
    diff=full[:,:,0].sum(axis=0)-img[ids]
    common=dict(time=t[:-1].reshape(-1,16).mean(axis=1)-t.mean(),region=regions[ids])
    records={}
    for code in (5,6,7,8):
        selected=common['region']==code
        label='N'+str(code-4)
        a=np.ascontiguousarray(full[:,selected,0])
        b=np.ascontiguousarray(full[:,selected,1])
        path=dst/(label+'.npz')
        np.savez(path,time=common['time'],S=a,R=b)
        u=a.astype(np.complex128).sum(0)
        v=b.astype(np.complex128).sum(0)
        rho=abs(np.vdot(u,v))/np.linalg.norm(u)/np.linalg.norm(v)
        assert rho>.95
        records[label]=dict(count=len(u),rho=float(rho),power=float((abs(u)**2).mean()),
            watt=float((abs(v)**2).sum()),relative_change=float(np.linalg.norm(diff[selected])/np.linalg.norm(img[ids][selected])),
            history_sha256=sha(path))
    save(dst/'tile.json',dict(source=sha(HERE/'input.json'),plan=sha(HERE/'calibration-plan.json'),code=[sha(Path(__file__)),sha(HERE/'blocks.cpp')],
            bands=records,position_error_m=error,regions=ranges,um_per_rad=UM,dt=float(np.diff(common['time']).mean()),note="The last tile sample lies outside the 2054 complete blocks. Power uses arbitrary image units."))
    print(records)

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('tile','meta','work'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    a.work.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        recover(a.tile,a.meta,a.work,kernel(tmp))


