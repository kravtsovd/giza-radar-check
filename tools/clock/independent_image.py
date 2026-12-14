"""Direct CPU backprojection for the fixed Khafre comparison in independent_plan.json.
References in independent_geometry.py and the pulse manifests.
No site coordinates or timing are fitted on the image.
"""
import numpy as np
from scipy import fft
from pathlib import Path
import argparse
import ctypes
import hashlib
from xml.etree import ElementTree as ET
import json
import os
import subprocess
import tempfile
import time
import independent_geometry as theory

HERE=Path(__file__).resolve().parent
PLAN=HERE/'independent_plan.json'
PIN='de29140d0770060028585bd01b89be18c9c23642c6fb992564a3e557393bea6c'
PYRAMID='khafre'
GEOM=theory.PYRAMIDS[PYRAMID]
FILES=('independent_geometry.py','independent_backproject.cpp','independent_image.py')


def sha(x):
    return hashlib.sha256(x).hexdigest()


def check_plan():
    assert sha(PLAN.read_bytes())==PIN
    config=json.loads(PLAN.read_bytes())
    assert config['lat_lon_side_height']==list(GEOM)
    for file,d in config['source_hashes'].items():
        assert sha((HERE/file).read_bytes())==d
    return config


CFG=check_plan()


def signature(files=FILES):
    return sha(PIN.encode()+b''.join((HERE/file).read_bytes() for file in files))


def write(file,value):
    tmp=file.with_suffix(file.suffix+'.partial')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(file)


def save(file,**kw):
    tmp=file.with_suffix(file.suffix+'.partial')
    with tmp.open('wb') as f:np.savez(f,**kw)
    tmp.replace(file)


def load_cpp(temp):
    dst=Path(temp)/'kernel.so'
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared',str(HERE/FILES[1]),'-o',str(dst)],check=True)
    lib=ctypes.CDLL(str(dst))
    func=lib.accumulate
    f=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
    c=np.ctypeslib.ndpointer(np.complex64,flags='C_CONTIGUOUS')
    func.argtypes=[ctypes.c_int]*4+[f,f,f,c,f,ctypes.c_float,ctypes.c_float,c,c,ctypes.c_int]
    func.restype=ctypes.c_int
    return func


def grid(g,s):
    side,H=GEOM[2:]
    los=theory.unit(-g['p'][len(g['p'])//2])
    rg=theory.unit(los-(los@g['up'])*g['up'])
    cy=float(s['center']@g['az'])
    cx=float(s['center']@rg-H/(2*np.tan(g['inc'])))
    rows=s['rows']
    # https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7679807634
    tail=32 if g['fc']<9.62e9 else 0
    cols=int((np.sqrt(2)*(side+40)+60+1.3*H)/g['dr'])|1
    assert rows*cols<=4000000
    a=np.arange(rows+tail,dtype=np.float32)-np.float32(rows//2)
    r=np.arange(cols,dtype=np.float32)-np.float32(cols//2)
    return dict(u=rg,cy=cy,cx=cx,rows=rows,cols=cols,
                x=np.float32(cx)+np.float32(g['dr'])*r,
                y=np.float32(cy)+np.float32(g['da']/4)*a)


def rc(g,s,gr,EN,height):
    offset=EN[:,:1]*s['east']+EN[:,1:]*s['north']
    r=np.sum(offset*g['az'],axis=-1)/(g['da']/4)+gr['rows']//2
    c=(np.sum(offset*gr['u'],axis=-1)+(GEOM[3]/2-height)/np.tan(g['inc']))/g['dr']+gr['cols']//2
    return np.stack([r,c],axis=1)


def inputs(folder,day,raw,g):
    f=folder/theory.DAY[day]
    q=json.loads((HERE/'native-input.json').read_bytes())[list(theory.DAY).index(day)]
    path=raw/q['file']
    assert path.stat().st_size==q['size_bytes'] and g['url']==q['source']
    item=json.loads((HERE/'pulses.json').read_bytes())[theory.DAY[day]]
    with path.open('rb') as reader:
        for u in item['parts'].values():
            reader.seek(u['offset'])
            assert sha(reader.read(u['bytes']))==u['sha256']
    head=(f/'header.bin').read_bytes().split(b'\x0c')[0].decode().splitlines()
    meta=dict(v.split(' := ',1) for v in head[1:] if ' := ' in v)
    xml=ET.parse(f/'source.xml').getroot()
    for el in xml.iter():el.tag=el.tag.split('}')[-1]
    assert [xml.findtext(k) for k in ('Data/SignalArrayFormat','Data/Channel/SignalArrayByteOffset','Global/SGN')]==['CI4','0','1']
    nrow=int(xml.findtext('Data/Channel/NumVectors'))
    n=int(xml.findtext('Data/Channel/NumSamples'))
    assert int(meta['SIGNAL_BLOCK_SIZE'])==nrow*n*4
    start=g['first']
    count=g['count']
    off=int(meta['SIGNAL_BLOCK_BYTE_OFFSET'])+4*start*n
    buf=np.memmap(path,mode='r',dtype='>i2',offset=off,shape=(count,n,2))
    pv=np.memmap(f/'pvp.bin',mode='r',dtype='>f8').reshape(nrow,-1)[start:start+count]
    def pvfield(name):return pv[:,int(xml.findtext('PVP/'+name+'/Offset'))].astype(float)
    amp=pvfield('AmpSF')
    step=pvfield('SCSS')
    assert min(amp)>0 and np.ptp(step)==0 and g['good']==g['count']
    return buf,amp.astype(np.float32),float(step[0]),off


def paths(g,gr):
    def one(a):
        r=np.linalg.norm(a,axis=1)
        out=[r,r*r,np.sum(a*gr['u'],axis=1)/r,np.sum(a*g['az'],axis=1)/r]
        return np.stack(out,axis=1)
    return np.ascontiguousarray(np.concatenate((one(g['p']),one(g['q'])),axis=1),dtype=np.float32)


def profiles(data,amp,win,factor):
    n,N,_=data.shape
    M=8*N
    h=N//2
    z=data[:,:,0].astype('f')+np.complex64(1j)*data[:,:,1].astype('f')
    # SarPy read_chip (raw=False) already scales each pulse. The pinned port scales again.
    z*=amp[:,None]
    z*=win
    if factor==2:z*=amp[:,None]
    pad=np.zeros((n,M),np.complex64)
    pad[:,:h]=z[:,h:]
    pad[:,-h:]=z[:,:h]
    return fft.ifft(pad,axis=1,norm='forward',overwrite_x=True,workers=1)


def direct_check(gr,z,coef,amp,per,turn,out,alt,both):
    rr=np.linspace(0,out.shape[0]-1,7).astype(int)
    cc=np.linspace(0,out.shape[1]-1,7).astype(int)
    x,y=gr['x'][cc],gr['y'][rr,None]
    r=x*x+y*y
    result=np.zeros((7,7),np.complex64)
    norm=np.zeros((7,7))
    single=result.copy()
    for j,(q,p) in enumerate(zip(z,coef)):
        def path(row):
            m=r-(np.float32(2)*row[0])*(y*row[3]+x*row[2])
            return m/(np.sqrt(m+row[1])+row[0])
        d=path(p)+path(p[4:])
        u=np.remainder(d*np.float32(per),np.float32(len(q)))
        k=np.floor(u)
        t=u-k
        i=k.astype(int)%len(q)
        sample=q[i]*(1-t)+q[(i+1)%len(q)]*t
        theta=np.remainder(d*np.float32(turn),np.float32(1))*np.float32(2*np.pi)
        m=sample*(np.cos(theta)+np.complex64(1j)*np.sin(theta))
        result+=m;single+=m/amp[j]
        norm+=abs(m)
    sel=np.ix_(rr,cc)
    a=float(np.max(abs(out[sel]-result)/np.maximum(norm,1e-12)))
    b=float(np.max(abs(alt[sel]-single)/np.maximum(norm/float(max(amp)),1e-12))) if both else None
    assert a<1e-5 and (not both or b<1e-5),(a,b)
    return dict(sites=49,max_abs_over_sum_abs=a,once=b)

def name(day,start):
    if day not in theory.DAY or start not in CFG['initial']:raise ValueError('Unexpected block')
    return day+'_'+str(start)


def apply(block,g,gr,coeff,raw,amp,step,offset,work,micro):
    first=g['first'];day=block.split('_')[0]
    total=g['count']
    both=day=='20240916' and first==100000
    path=work/(block+'_image.npz')
    info=work/(block+'_image.json')
    key=signature()
    if not micro and path.is_file() and info.is_file():
        m=json.loads(info.read_bytes())
        if m['code']==key and m['npz']==sha(path.read_bytes()):
            print(block,'existing image verified')
            return
    n,N,_=raw.shape
    assert n==total
    if micro:
        n=8
        gr={**gr,'x':np.ascontiguousarray(gr['x'][::12]),'y':np.ascontiguousarray(gr['y'][::11])}
    win=np.hamming(N).astype(np.float32)
    per=step*8*N/theory.C
    turn=g['fc']/theory.C
    image=np.zeros((len(gr['y']),len(gr['x'])),np.complex64)
    other=np.zeros_like(image) if both else np.zeros(1,np.complex64)
    source=hashlib.sha256()
    stepn=32
    started=time.time()
    with tempfile.TemporaryDirectory() as td:
        add=load_cpp(td)
        for i in range(0,n,stepn):
            j=min(i+stepn,n)
            source.update(raw[i:j].tobytes())
            q=profiles(raw[i:j],amp[i:j],win,2)
            assert q.shape==(j-i,N*8)
            rc0=add(j-i,*image.shape,N*8,gr['x'],gr['y'],coeff[i:j],q,amp[i:j],per,turn,image,other,int(both))
            if rc0:raise ArithmeticError(rc0)
            if i==0:
                test=direct_check(gr,q,coeff[i:j],amp[i:j],per,turn,image,other,both)
                if both:
                    single=profiles(raw[i:j],amp[i:j],win,1)
                    residual=np.linalg.norm(single-q/amp[i:j,None])/np.linalg.norm(single)
                    test['factor_relative_error']=float(residual)
                    assert residual<5e-6
                print(block,'check',test,flush=True)
            if j==stepn or j%1024==0 or j==n:
                print(block,'focus',j,n,round(time.time()-started,2),flush=True)
    if micro:return
    output=dict(image=image)
    if both:output['once']=other
    report={}
    for label,u in output.items():
        hi=float(abs(u[:gr['rows']]).max())
        assert hi>0 and np.all(np.isfinite(u))
        u/=np.float32(hi)
        report[label]=dict(max_abs=hi,normalized_rms=float(np.sqrt(np.mean(abs(u)**2))))
    if both:
        v=other/np.linalg.norm(other);w=image/np.linalg.norm(image)
        report['relative']=dict(cosine=float(abs(np.sum(v*w.conj()))),normalized_distance=float(np.linalg.norm(v-w)))
    save(path,**output)
    write(info,dict(day=day,first=first,count=n,source=g['url'],pvp_sha256=g['hash'],signal_offset=offset,
                    signal_bytes=n*N*4,signal_sha256=source.hexdigest(),code=key,shape=list(image.shape),native_rows=gr['rows'],
                    normalized=report,spacing_m=[g['da']/4,g['dr']],amp_sf=[float(min(amp)),float(max(amp))],
                    phase_sign=-1,center=[gr['cy'],gr['cx']],test=test,npz=sha(path.read_bytes())))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--day',choices=list(theory.DAY),required=True)
    parser.add_argument('--start',type=int,choices=CFG['initial'],required=True)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--micro',action='store_true')
    a=parser.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    g=theory.fields(a.cache,a.day,a.start)
    s=theory.site(g,PYRAMID)
    gr=grid(g,s)
    apply(name(a.day,a.start),g,gr,paths(g,gr),*inputs(a.cache,a.day,a.raw,g),a.work,a.micro)


if __name__=='__main__':main()

