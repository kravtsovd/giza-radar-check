"""Audit episode and clip overlap without assuming the offset or continuity inside a short.
No audio files are distributed. Supply files VIDEO_ID-original.m4a from each linked source.
"""
import argparse
from pathlib import Path
import subprocess,hashlib,json
import numpy as np
from scipy.signal import fftconvolve

RATE=8000
PAIR=('xppvtmE3pVo','rH54D8zKx70')
SOURCE="cpmXyc-2UqM"
SHORTS={"wNVvHiTeT00":4226,"zhpa8LK2Trw":4783}


def read(p,start,duration):
    s=subprocess.check_output(["ffmpeg","-loglevel","error","-nostdin","-threads","1","-ss",str(start),"-t",str(duration),"-i",str(p),"-ac","1","-ar",str(RATE),"-f","s16le","-"])
    return np.frombuffer(s,dtype="<i2").astype(float)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    src={k:a.audio/(k+"-original.m4a") for k in (*PAIR,*SHORTS,SOURCE)}
    result=dict(sources={},same_file={},clips={},method="For each non-overlapping four seconds in the short, compare the decoded mono signal to every possible offset in a selected window of 175 or 280 seconds. Changes of offset reveal edits. Shared delivery may lower the score, so only strong matches establish source overlap.")
    for k,path in src.items():
        h=hashlib.sha256()
        with path.open("rb") as f:
            while buf:=f.read(1024*1024):
                h.update(buf)
        result["sources"][k]=dict(url="https://www.youtube.com/watch?v="+k,sha256=h.hexdigest())
    same=len({result['sources'][k]['sha256'] for k in PAIR})==1
    # independent encodes can differ in their headers. Check distant portions in decoded samples.
    result["same_file"]["identical"]=same
    for t in (30,600,1770,3000,4504,5900,6990):
        x,y=[read(src[k],t,8) for k in PAIR]
        result["same_file"][str(t)]=dict(correlation=float(np.corrcoef(x,y)[0,1]),zero_difference=bool(np.array_equal(x,y)))
    for k,start in SHORTS.items():
        x,y=read(src[k],0,62),read(src[SOURCE],start,280 if k=="zhpa8LK2Trw" else 175)
        records=[]
        w=4*RATE
        cum=np.r_[0.,np.cumsum(y)]
        cum2=np.r_[0.,np.cumsum(y*y)]
        ss=np.maximum(0.,cum2[w:]-cum2[:-w]-(cum[w:]-cum[:-w])**2/w)
        for t in range(0,len(x)-w+1,w):
            block=x[t:t+w]
            z=block-np.mean(block)
            r=fftconvolve(y,z[::-1],mode='valid')/np.sqrt(np.maximum(1.,ss*np.sum(z*z)))
            off=int(np.argmax(abs(r)))
            records.append(dict(s=t/RATE,match=start+off/RATE,score=float(r[off]),offset=start+(off-t)/RATE))
        result["clips"][k]=dict(source=SOURCE,blocks=records,absolute_over_0p5=sum(abs(t["score"])>.5 for t in records))
    a.out.write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")


if __name__=='__main__':
    main()
