"""Repeat the pulse extraction in two disjoint intervals of range spatial frequency."""
from pathlib import Path
from argparse import ArgumentParser
import hashlib
import time
import json
import numpy as np
from pull import start,sample,ROOT,digest,C,hann,fft
from motion_io import read,filehash,DAYS,unpack


def check():
    file=ROOT/'transfer-phase-plan.json'
    plan=read(file)
    for v,h in plan['prior'].items():assert filehash(ROOT/(v+'.json'))==h
    return filehash(file)


def lanes(y,lo,hi,s,band0):
    # split by the continuous projected frequency. Each raw complex coefficient contributes to at most one output.
    f=s['carrier']; df=s['step']
    band=band0*.5
    b=s['b'][lo:hi,None]
    half=int(np.ceil(band/(2*np.min(b)*df)))+1
    p=np.arange(-half,half+1)
    rr=s['grid_r'][:264]
    aa=s['grid_a'][:264]
    l=2*(b*rr+s['a'][lo:hi,None]*aa)+s['delta'][lo:hi,None]
    n=fft.next_fast_len(2*len(p))
    out=np.empty((hi-lo,len(rr),2),np.complex64)
    limits=[]
    upper=None
    for j,sign in enumerate([-1.,1.]):
        fc=f+sign*band*.5
        offset=np.rint((fc/b-f)/df).astype(int)
        ix=y.shape[1]//2+offset+p
        assert ix.min()>=0 and ix.max()<y.shape[1]
        q=(f+(offset+p)*df)*b-f
        assert np.all((q[:,0]<fc-f-band*.5)&(q[:,-1]>fc-f+band*.5))
        w=hann((q-sign*band*.5)*2/band)
        if j==0:
            assert (q[w>0]<0).all()
            upper=np.where(w>0,ix,0).max(axis=1)
        else:
            assert (q[w>0]>0).all()
            assert np.all(np.where(w>0,ix,y.shape[1]).min(axis=1)>upper)
        limits.extend([float(q[w>0].min()),float(q[w>0].max())])
        w=(w/w.sum(axis=1)[:,None]).astype('f')
        z=y[np.arange(hi-lo)[:,None],ix]
        a=np.zeros((hi-lo,n),np.complex64)
        a[:,p]=(z[:,:,0].astype('f')+1j*z[:,:,1].astype('f'))*w
        r=fft.ifft(a,axis=1,norm='forward',workers=1,overwrite_x=True)
        val=sample(r,l*(df*n/C))
        arg=l*(f+offset*df)-2*fc*rr
        out[:,:,j]=val*s['w'][lo:hi,None]*np.exp((2j*np.pi/C)*arg)
    return out,np.array(limits)


def extract(args,day):
    runhash=check()
    meta,s,_,_=start(args,day)
    src=args.work/'pass'/day
    base=read(src/'complete.json')
    assert base['layout']==meta and filehash(src/'time.npy')==base['time_array']
    n=len(s['ix'])
    out=args.work/'bands'/day
    out.mkdir(exist_ok=True,parents=True)
    file=out/'bands.npy'
    shape=(n,264,2)
    arr=np.lib.format.open_memmap(file,mode='r+' if file.exists() else 'w+',dtype='<c8',shape=shape)
    assert arr.shape==shape
    bw=meta['bandwidth_hz']
    header=dict(template=runhash,date=day,code=filehash(Path(__file__)),reader=filehash(ROOT/'pull.py'),
        from_complete=filehash(src/'complete.json'),base=base['signal_array'],time=base['time_array'],
        raw=meta['source']['source'],raw_sha256=meta['source']['sha256'],shape=list(shape),bandwidth_each_hz=bw/2,
        nominal_hz=[s['carrier']-bw/4,s['carrier']+bw/4],order=['lower','upper'])
    rec=out/'run.json'
    if rec.exists():
        note=read(rec)
        assert note['setup']==header
        done=note['processed']
    else:done=[]
    def save():
        p=out/'run.partial'
        p.write_text(json.dumps(dict(setup=header,processed=done),default=unpack,indent=2,allow_nan=False)+'\n')
        p.replace(rec)
    w=s['width']
    tic=time.monotonic()
    with s['path'].open('rb') as reader:
        for j,row in enumerate(base['blocks']):
            a=row['first']; e=row['end']
            if j<len(done):
                assert done[j]['raw']==row['signal'] and done[j]['bands']==digest(arr[a:e].tobytes())
                continue
            if args.stop and j>=args.stop:return
            h=hashlib.sha256()
            reader.seek(s['off']+row['pulse_start']*w*4)
            last=row['pulse_end_exclusive']
            stats=[]
            for p in range(row['pulse_start'],last,64):
                v=min(p+64,last)
                buf=reader.read((v-p)*w*4)
                h.update(buf)
                r=np.frombuffer(buf,'>i2').reshape(-1,w,2)
                b=int(np.searchsorted(s['ix'],v))
                if b>a:
                    ids=s['ix'][a:b]
                    block=r if (v-p)==(b-a) else r[ids-p]
                    arr[a:b],limits=lanes(block,a,b,s,bw)
                    stats.append(limits)
                    a=b
            assert h.hexdigest()==row['signal'] and a==e
            part=arr[row['first']:e]
            assert np.isfinite(part).all()
            arr.flush()
            limits=np.stack(stats)
            done.append(dict(raw=h.hexdigest(),bands=digest(part.tobytes()),first=row['first'],end=e,
                    edges_hz=[min(limits[:,0]),max(limits[:,1]),min(limits[:,2]),max(limits[:,3])]))
            save()
            print(day,j+1,len(base['blocks']),e,round(time.monotonic()-tic,1),flush=True)
    assert len(done)==len(base['blocks'])
    summary=dict(**header,count_blocks=len(done),sample_sha256=filehash(file),run_sha256=filehash(rec),
        raw_in_separate_bands=all(r['edges_hz'][1]<0<r['edges_hz'][2] for r in done),
        min_projected_gap_hz=min(r['edges_hz'][2]-r['edges_hz'][1] for r in done))
    assert summary['raw_in_separate_bands']
    (out/'record.json').write_text(json.dumps(summary,default=unpack,indent=2,allow_nan=False)+'\n')
    print(day,'complete',summary['sample_sha256'],flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    for k in ('root','work','raw'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--days',nargs='+',default=DAYS)
    ap.add_argument('--stop',type=int)
    args=ap.parse_args()
    for day in args.days:extract(args,day)

