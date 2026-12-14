"""Check the two clap demonstrations. Source video https://www.youtube.com/watch?v=9atOddmhpJ4&t=376s .
Supply the 103 seconds of audio from t=376. Re-encoding and event offsets can affect peak rankings.
No downloaded sound is distributed here. Inputs and scope are in eva_readings.json.
"""
from pathlib import Path
import numpy as np
from scipy import signal
import hashlib, json, argparse, subprocess

FS=24000
START=376
SOURCES='https://www.youtube.com/watch?v=9atOddmhpJ4'
TEST='https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7683102637'
BAND=np.arange(50,1002,2)
# these bounds select complete playback events without assuming pitch.
BOUNDS=[(376.04,376.24),(390.82,391.10),(419.57,419.80),(422.31,422.62)]
LABELS=['Queen 1','Subterranean 1','Queen 2','Subterranean 2']


def decode(file):
    raw=subprocess.check_output(['ffmpeg','-nostdin','-loglevel','error','-threads','1','-i',str(file),
                         '-ar',str(FS),'-ac','1','-f','f32le','-'])
    return np.frombuffer(raw,dtype='<f4').astype(float)


def start_index(t):
    return int(round((t-START)*FS))


def onset(x,a,b):
    i,j=start_index(a),start_index(b)
    # First high-frequency transient crossing -25 dBFS in 2 ms rms.
    fast=signal.sosfilt(signal.butter(4,1600,fs=FS,btype='highpass',output='sos'),x[i:j])
    level=10*np.log10(1.e-16+np.mean(fast[:len(fast)//48*48].reshape(-1,48)**2,axis=1))
    return i+48*int(np.argmax(level>=-25)),float(level.max())


def match(x,pos,other):
    n=int(.40*FS)
    u=x[pos:pos+n].copy()
    u-=u.mean()
    a=max(0,other-round(.2*FS))
    z=x[a:other+n+round(.2*FS)]
    def energy(f):
        r=np.cumsum(np.r_[0.,f])
        return r[n:]-r[:-n]
    power=energy(z*z)-energy(z)**2/n
    r=signal.correlate(z,u,mode='valid',method='fft')/np.sqrt(power*np.sum(u*u))
    j=int(np.argmax(abs(r)))
    return dict(correlation=r[j],shift_from_event_ms=(a+j-other)/FS*1000,matched_time_s=START+(a+j)/FS)


def peaks(y):
    power=abs(np.fft.rfft(y*np.hanning(len(y)),FS//2))[25:501]
    db=20*np.log10(np.maximum(power,1.e-15)*4/len(y))
    winners=signal.find_peaks(db,distance=3)[0].tolist()
    for ix,close in [(0,1),(len(db)-1,len(db)-2)]:
        if db[ix]>db[close]:winners.append(ix)
    winners=sorted(winners,key=lambda n:-db[n])
    scores={}
    for target in (119,472):
        scores[str(target)]={}
        for tol in (2,5):
            select=np.where(abs(BAND-target)<=tol)[0]
            best=select[np.argmax(db[select])]
            scores[str(target)][str(tol)]=dict(best_hz=int(BAND[best]),max_minus_best_db=db.max()-db[best],
                           rank=int((db>db[best]).sum()+1),local_max=bool(best in winners))
    return dict(leading_hz_dbfs=[[BAND[ix],db[ix]] for ix in winners[:8]],targets=scores,
                rms_dbfs=10*np.log10(np.mean(y*y)+1.e-16),spectrum_dbfs=db.round(5))


def measure(file):
    x=decode(file)
    starts=[onset(x,a,b) for a,b in BOUNDS]
    measurements=[]
    for k,(pos,mx) in enumerate(starts):
        matches={LABELS[j]:match(x,pos,other) for j,(other,_) in enumerate(starts) if j!=k}
        measurements.append(dict(label=LABELS[k],time=START+pos/FS,high_max=mx,matches=matches,
            first=peaks(x[pos:pos+12000]),late=peaks(x[pos+2400:pos+12000]),
            before=peaks(x[max(0,pos-12000):pos]),after=peaks(x[pos+21600:pos+33600])))
    return dict(source=SOURCES+'&t=376s',plan=TEST,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
       sample_rate=FS,grid_hz=BAND,playback=measurements)


def numeric(a):
    if isinstance(a,np.generic):return a.item()
    if isinstance(a,np.ndarray):return a.tolist()
    raise TypeError(type(a))


def sensitivity(x,starts):
    """Diagnostics chosen after the main read. Include the full scale of timing and taper choices."""
    cases=[]
    for j,(i,_) in enumerate(starts):
        label=[119,472][j%2]
        for offset in [0,.05,.1,.2]:
            for length in [.25,.4,.5,.7]:
                a=i+round(FS*offset)
                wave=x[a:a+round(FS*length)]
                for w,window in [('hann',np.hanning(len(wave))),('rect',np.ones(len(wave)))]:
                    hz=np.fft.rfftfreq(FS*2,1/FS)
                    spectrum=abs(np.fft.rfft(wave*window,FS*2))
                    mask=(hz>=50)&(hz<=1000)
                    mark=(abs(hz-label)<=5)
                    ratio=20*np.log10(max(spectrum[mask])/max(spectrum[mark]))
                    cases.append(dict(event=j,start=offset,duration=length,taper=w,
                                top_hz=hz[mask][np.argmax(spectrum[mask])],gap_db=ratio))
    return cases


def repeat_details(x,starts):
    rows=[]
    for i,j in [(0,2),(1,3),(0,1),(0,3),(1,2),(2,3)]:
        p,q=starts[i][0],starts[j][0]
        fit=match(x,p,q)
        b=start_index(fit['matched_time_s'])
        head=x[p:p+12000]
        tail=x[b:b+12000]
        correlations=[]
        for f0,f1 in [(50,150),(150,300),(300,1000),(1000,4000),(4000,9000)]:
            band=signal.sosfiltfilt(signal.butter(3,[f0,f1],btype='bandpass',fs=FS,output='sos'),[head,tail])
            correlations.append([f0,f1,np.corrcoef(band)[0,1]])
        rows.append(dict(pair=[i,j],matched=fit,filtered_correlations=correlations))
    return rows


def main(file,output):
    q=measure(file)
    x=decode(file)
    starts=[onset(x,a,b) for a,b in BOUNDS]
    assert all(v>-25 for _,v in starts)
    q['signal']='Mono playback, 24000 Hz. First transient above -25 dBFS after 1600 Hz high pass. Onsets estimated on 2 ms blocks in stated search limits.'
    q['spectrum']='Hann windows on 0-500 and 100-500 ms after each onset. 2 Hz bins, zero padding for shorter clips. Rank 1 is strongest among 476 bins from 50 to 1000 Hz. Report peak differences relative to the strongest bin in that window. RMS in digital full-scale units only.'
    q['limits']='Successive playbacks and lossy audio. Short preceding or following excerpts may include speech or gating. No reference waveform, room positions, gain calibration or one-to-one mapping to the plotted sweeps is given.'
    q['bounds']=BOUNDS
    q['sensitivity_after_read']=sensitivity(x,starts)
    q['repeats_after_read']=repeat_details(x,starts)
    output.write_text(json.dumps(q,default=numeric,indent=1,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sample',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    main(args.sample,args.output)

