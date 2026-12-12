"""Read and authenticate the original eight groups of public FX samples. See apex-plan.json."""
from pathlib import Path
from xml.etree import ElementTree
from scipy.fft import next_fast_len
import ctypes as ct
import hashlib,json
import numpy as np
import os,subprocess
from functools import lru_cache
from apex_reference import C,ecef,range_match

HERE=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
finger=lambda p:sha(p.read_bytes())
read=lambda p:json.loads(p.read_bytes())
PLAN=read(HERE/'apex-plan.json')
if finger(HERE/'apex-picks.json')!=PLAN['picks']:raise ValueError('Pick list changed')
ROWS=read(HERE/'apex-picks.json')['blocks']
D=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
I=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
Z=np.ctypeslib.ndpointer(np.complex128,flags='C_CONTIGUOUS')

def build(temp):
    dest=Path(temp)/'apex_fx.so'
    subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-O3','-fPIC','-shared',str(HERE/'apex_fx.cpp'),'-o',str(dest)],check=True)
    kernel=ct.CDLL(str(dest)).project
    kernel.argtypes=[Z,D,ct.c_int,ct.c_int,ct.c_double,ct.c_double,ct.c_int,ct.c_int,
                     ct.c_double,ct.c_double,ct.c_double,ct.c_double,I,D,ct.c_int,Z]
    kernel.restype=None
    return kernel

def load(folder,row):
    # analysis Match the historical ledger byte for byte before evaluating a new waveform. Never include a local path.
    file=folder/row['product']
    size=file.stat().st_size
    assert size==row['size']
    receipt={}
    ids=np.array(row['shaped_ids'],dtype='>i8')
    assert sha(ids.tobytes())==row['ids_sha256']
    shape=ids.shape
    ids=ids.ravel().astype(int)
    with file.open('rb') as f:
        def chunk(label,a,n):
            f.seek(a)
            b=f.read(n)
            assert len(b)==n
            receipt[label]=[label,int(a),int(n),size,sha(b)]
            return b
        head=chunk('header',0,1024).split(b'\x0c')[0].decode().splitlines()
        off={k:int(v) for k,v in [l.split(' := ') for l in head[1:]] if k.endswith(('_BYTE_OFFSET','_SIZE'))}
        root=ElementTree.fromstring(chunk('xml',off['XML_BLOCK_BYTE_OFFSET'],off['XML_BLOCK_SIZE']))
        for el in root.iter():el.tag=el.tag.split('}')[-1]
        assert root.findtext('Data/SignalArrayFormat')=='CI4' and root.findtext('Global/SGN')=='1'
        assert root.findtext('Global/DomainType')=='FX' and root.findtext('Data/NumCPHDChannels')=='1'
        assert root.findtext('Data/Channel/CompressedSignalSize') is None
        stride=int(root.findtext('Data/NumBytesPVP'))
        loc=off['PVP_BLOCK_BYTE_OFFSET']+int(root.findtext('Data/Channel/PVPArrayByteOffset'))
        base=off['SIGNAL_BLOCK_BYTE_OFFSET']+int(root.findtext('Data/Channel/SignalArrayByteOffset'))
        n=int(root.findtext('Data/Channel/NumSamples'))
        first=int(ids.min());count=int(ids.max()+1-first)
        pvp=chunk(f'pvp-{first}-{count}',loc+first*stride,count*stride)
        fields={}
        for k in ('TxTime','TxPos','RcvPos','SRPPos','FX1','FX2','SC0','SCSS','SIGNAL','AmpSF'):
            item=root.find('PVP/'+k)
            if item is None and k=='AmpSF':
                fields[k]=np.ones(len(ids))
                continue
            width=int(item.findtext('Size'))
            data=np.ndarray((count,width),dtype='>i8' if k=='SIGNAL' else '>f8',buffer=pvp,offset=8*int(item.findtext('Offset')),strides=(stride,8))
            fields[k]=np.array(data[ids-first],dtype=float).squeeze()
        assert np.all(fields['SIGNAL']==1)
        sig=np.empty((len(ids),n,2),dtype=np.int16)
        for j,i in enumerate(ids):
            sig[j]=np.frombuffer(chunk(f'signal-{i}',base+int(i)*n*4,n*4),dtype='>i2').reshape(n,2)
    fp=sha(json.dumps([receipt[k] for k in sorted(receipt)],separators=(',',':')).encode())
    assert fp==row['fingerprint']['selected_parts_sha256'] and len(receipt)==row['fingerprint']['expected_selected_parts']
    return shape,sig,fields,fp

@lru_cache(maxsize=32)
def taper(n):
    w=np.hanning(n)
    return w/w.sum()

def project(folder,row,kernel):
    shape,raw,h,fp=load(folder,row)
    positions=ecef([row['target']],PLAN['origin'])
    delay=np.zeros(len(raw))
    for key in ('TxPos','RcvPos'):
        delay+=np.linalg.norm(h[key]-positions,axis=1)-np.linalg.norm(h[key]-h['SRPPos'],axis=1)
    delay/=C
    tx=h['TxTime'].reshape(shape)
    cos=np.cos(2*np.pi*PLAN['primary_hz']*(tx-tx.mean())).ravel()
    levels=[0,*PLAN['primary_mm']]
    measured=np.empty((len(raw),1+len(levels)),complex)
    assert levels==[0,2,1,.5,.2,.1]
    # The old gain is a frozen scalar. Recompute it from the unaltered direct outputs and reject any discrepancy.
    reference=row['gain']
    gains=np.r_[0,np.repeat(float(reference),len(levels))]
    states=np.array([0,*range(len(levels))],dtype=np.int32)
    n=raw.shape[1];nfft=next_fast_len(4*n)
    checks=[]
    lo=np.empty(len(raw),int);hi=lo.copy()
    carrier=np.empty(len(raw))
    for j,pulse in enumerate(raw):
        g={k:a[j] for k,a in h.items()}
        sig=pulse[:,0].astype(float)+1j*pulse[:,1].astype(float)
        sc=g['SC0'];df=g['SCSS'];tf=float(delay[j])
        frequencies=sc+df*np.arange(n)
        l,r=np.searchsorted(frequencies,[g['FX1'],g['FX2']])
        r+=int(r<n and g['FX2']==frequencies[r])
        lo[j]=l;hi[j]=r
        carrier[j]=frequencies[(l+r)//2]
        assert abs(tf*nfft*df)<nfft/2 and r-l>n/4
        adc=gains/g['AmpSF']
        kernel(sig,taper(r-l),l,r,sc,df,nfft,1,g['AmpSF'],tf,tf,cos[j],states,adc,len(states),measured[j])
        if j in (0,len(raw)//2,len(raw)-1):
            for m,state in enumerate(states):
                shifted=sig.copy()
                shifted[l:r]+=adc[m]*np.exp(2j*np.pi*frequencies[l:r]*(tf+2*levels[state]*.001*cos[j]/C))
                expected=range_match(shifted,g,positions,1)[0][0]
                err=abs(expected-measured[j,m])/reference
                assert err<2e-7
                checks.append(float(err))
    gain=10*np.median(abs(measured[:,0]))
    assert abs(gain/reference-1)<1.e-7
    return dict(shape=shape,real=measured[:,0],time=tx,carrier=carrier.reshape(shape),mixed=measured[:,1:],delay=delay,
                df=h['SCSS'],nfft=nfft,lo=lo,hi=hi,reference=reference,gain_check=gain,checks=checks,identity=fp)

