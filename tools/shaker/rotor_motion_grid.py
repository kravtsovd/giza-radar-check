"""Measure the frequency step from the natural movement of echoes across delay bins.
The test uses just the raw arrays, timestamps and header. See rotor_motion_grid_plan.txt and issue 30.
"""
# mixed phase derivatives link delay drift and Doppler without the satellite orbit or the focused image.
from argparse import ArgumentParser
import hashlib,json
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from scipy import fft,signal
from rotor import N,FIRST,COLS,ROWS,FREF,DF,URL,meta,save,sha,HERE
from timing import vectors
from fetch import ROOT
NP=128
GAP=1536
CAND=np.arange(-168,169)/120.
F=np.r_[-36:-12,13:37]
REFERENCES=[100,120,144]
PLAN=HERE/'rotor_motion_grid_plan.txt'

def prepare(folder,work,raw):
    path=folder/URL.split('/')[-1]
    p=meta(path)[0]
    assert path.stat().st_size==N
    yield '20230308',URL,path,FIRST,COLS,.5*(p[:,0]+p[:,7]),np.ones(ROWS,bool),p[:,17],FREF,DF
    source=json.loads((ROOT/'native-input.json').read_bytes())
    for j,(name,day) in enumerate([('capella-cphd-sep','20240916'),('capella-cphd-oct','20241004')]):
        item,ix,tx,rx,f=vectors(name,work)
        d=source[j]
        path=raw/d['file']
        assert path.stat().st_size==d['size_bytes'] and d['source']==item['url']
        with path.open('rb') as z:
            for part in item['parts'].values():
                z.seek(part['offset'])
                assert hashlib.sha256(z.read(part['bytes'])).hexdigest()==part['sha256']
        props=dict(v.split(' := ',1) for v in (work/name/'header.bin').read_bytes().split(b'\x0c')[0].decode().splitlines() if ' := ' in v)
        xml=ET.parse(work/name/'source.xml').getroot()
        for x in xml.iter():x.tag=x.tag.split('}')[-1]
        assert xml.findtext('Data/SignalArrayFormat')=='CI4'
        off=int(props['SIGNAL_BLOCK_BYTE_OFFSET'])
        w=int(xml.findtext('Data/Channel/NumSamples'))
        t=.5*(f('TxTime')+f('RcvTime'))
        assert int(props['SIGNAL_BLOCK_SIZE'])==4*w*len(t)
        valid=f('SIGNAL','I8')==1
        f0=f
        def f(key,fmt='F8'):
            if key not in ('SCSS','SC0'):return f0(key,fmt)
            el=xml.find('PVP/'+key)
            assert el.findtext('Format')=='F8'
            return np.memmap(work/name/'pvp.bin','>f8','r').reshape((-1,item['layout']['stride']//8))[:,int(el.findtext('Offset'))]
        assert np.ptp(f('SCSS')[ix])==np.ptp(f('SC0')[ix])==0
        df=f('SCSS')[ix[0]]
        yield day,d['source'],path,off,w,t,valid,f('AmpSF'),f('SC0')[ix[0]]+(w//2)*df,df

def groups(t,valid):
    hi=len(t)-GAP-NP
    t0=np.arange(NP)/(NP-1)
    def usable(a):
        sl=slice(a,a+NP)
        v=t[sl]
        if not valid[sl].all():return False
        return np.max(np.abs(v-v[0]-t0*(v[-1]-v[0])))<=50e-9 and np.min(np.diff(v))>0
    used=set()
    for c in (np.arange(24)+.5)*hi/24:
        k=int(c)
        for r in range(hi//48):
            order=(k-r,k+r+1)
            if c-k>.5:order=order[::-1]
            start=next((x for x in order if 0<=x<=hi and usable(x) and usable(x+GAP)),None)
            if start is not None:break
        assert start is not None and start not in used
        used.add(start)
        yield start

def read(raw,start,w,amp,t):
    sl=slice(start,start+NP)
    b=raw[sl].copy()
    digest=hashlib.sha256(b.tobytes()).hexdigest()
    z=(b[:,:,0].astype('f')+1j*b[:,:,1].astype('f'))
    z*=np.float32(np.hanning(NP)*amp[sl]/np.mean(amp[sl]))[:,None]
    z*=np.hanning(w).astype('f')
    a=fft.fft(z,axis=0,workers=1,overwrite_x=True)[F]
    y=abs(fft.ifft(a,axis=1,workers=1,overwrite_x=True)).astype(float)
    y=np.minimum(y,8*np.sqrt((y*y).mean(axis=1,keepdims=True)))
    y-=y.mean(axis=1,keepdims=True)
    y/=np.linalg.norm(y,axis=1,keepdims=True)
    return y,float(t[sl].mean()),float((t[start+NP-1]-t[start])/(NP-1)),digest

def predict(x,y,base):
    n=x.shape[1]
    k0=-(n//2)
    spec=fft.fftshift(fft.fft(x,workers=1).conj()*fft.fft(y,workers=1),axes=1)/n
    result=np.empty((len(F),len(CAND)))
    diff=0.
    for j,k in enumerate(base):
        a=2j*np.pi*k/n
        # Exact trigonometric interpolation, with the unused imaginary Nyquist part dropped.
        v=signal.czt(spec[j],m=len(CAND),w=np.exp(a/120.),a=np.exp(-a*CAND[0]))
        result[j]=(v*np.exp(a*CAND*k0)).real
        if j in (0,len(F)-1):
            for ii in (0,168,268,288,312,336):
                ref=np.dot(spec[j],np.exp(a*CAND[ii]*(np.arange(n)+k0))).real
                diff=max(diff,abs(ref-result[j,ii]))
    assert diff<1e-7
    return result,diff

def describe(z):
    return dict(best=float(CAND[np.argmax(z)]),peak=float(z.max()),predicted_scores=z[np.array(REFERENCES)+168].tolist(),zero=float(z[168]))

def assess(day,url,path,off,w,t,valid,amp,carrier,df):
    raw=np.memmap(path,'>i2','r',offset=off,shape=(len(t),w,2))
    target=100 if day=='20230308' else 120
    rows=[]
    mat=[]
    for i,start in enumerate(groups(t,valid)):
        x,t1,d1,sha1=read(raw,start,w,amp,t)
        y,t2,d2,sha2=read(raw,start+GAP,w,amp,t)
        base=-F/(NP*.5*(d1+d2))*(t2-t1)*w*df/carrier
        z,diff=predict(x,y,base)
        q=z.reshape(2,len(F)//2,-1).mean(axis=1)
        mat.append(q)
        rows.append(dict(start=start,delay=t2-t1,steps=[d1,d2],sha256=[sha1,sha2],
                         dft_error=float(diff),**describe(q.mean(axis=0))))
        print(day,i+1,rows[-1]['best'],flush=True)
    curves=np.stack(mat)
    scores=curves.mean(axis=1)
    avg=scores.mean(axis=0)
    summary=describe(avg)
    signs=[describe(v) for v in curves.mean(axis=0)]
    wins=[int((scores[:,168+target]>scores[:,168+r]).sum()) for r in REFERENCES if r!=target]
    ok=bool(abs(summary['best']-target/120)<=.03 and all(abs(g['best']-target/120)<=.05 for g in signs)
            and min(wins)>=18 and avg[168+target]>.02)
    print(day,summary,signs,wins,ok,flush=True)
    return dict(source=url,df=float(df),carrier=float(carrier),samples=w,prediction=target/120,rows=rows,
                summary=summary,signs=signs,wins=wins,passed=ok,mean_by_sign=curves.mean(axis=0).tolist())

def run(folder,work,raw,out):
    details=dict(program=sha(Path(__file__)),plan=sha(PLAN),multipliers=CAND.tolist(),
                 predictions=[i/120 for i in REFERENCES],results={})
    for info in prepare(folder,work,raw):
        details['results'][info[0]]=assess(*info)
    save(out,details)

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    for name in ['folder','work','raw','out']:cli.add_argument(name,type=Path)
    run(**vars(cli.parse_args()))

