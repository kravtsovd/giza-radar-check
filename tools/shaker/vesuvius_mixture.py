"""Test channel mixtures and orbit alternatives for the two Vesuvius traces.

https://github.com/kravtsovd/giza-radar-check/issues/15#issuecomment-7663667251
Run vesuvius_records.py and station_days.py to get the data. The public
reproduction uses hashes and URLs, without redistributing station waveforms.
"""
from pathlib import Path
from datetime import datetime,timedelta,timezone
import argparse,hashlib,json
import numpy as np
from scipy.ndimage import maximum_filter1d
import vesuvius_records as records
import vesuvius_search as original
import vesuvius_error as chart
from station_days import requests_for

PLAN='https://github.com/kravtsovd/giza-radar-check/issues/15#issuecomment-7663667251'
HERE=Path(__file__).resolve().parent
OUT=HERE/'vesuvius_mixture.json'
F=100
BLOCK=100000


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def utc(t):
    return datetime.fromisoformat(t)


def stamp(t,j):
    return (t+timedelta(seconds=float(j)/F)).isoformat(timespec='milliseconds')


def inventory(folder,day):
    if day==17:
        return [(c,u,folder/f'check{20+i}.mseed') for i,(c,u) in enumerate(records.endpoints().items())]
    out=[(name,url,f) for name,url,f in requests_for(folder) if f.name.startswith('check'+str(day)+'_')]
    assert len(out)==6
    return out


def partial(path,name,t0):
    # never join samples across a recording gap. Some January 18 channels resume at slightly different instants.
    base=int(t0.timestamp())*records.NS
    n=(86400 if t0.day==18 else 251)*F
    x=np.zeros(n,dtype='<i4')
    written=0
    end=None
    err=0
    count=0
    gaps=[]
    expected='FDSN:IV_'+name.split('.')[1]+'__H_H_'+name[-1]
    with records.MS3RecordReader(str(path),unpack_data=True) as stream:
        for r in stream:
            assert r.sourceid==expected and r.samprate==F and r.formatversion==2
            assert r.samplecnt==r.numsamples and r.samplecnt>0
            start=r.starttime-base
            i=(start+records.DT//2)//records.DT
            err=max(err,abs(start-i*records.DT))
            assert err<=1000 and (end is None or end<=i)
            if end is None:assert i<=0
            elif end<i:
                assert t0.day==18 and 0<end<i<n
                gaps.append([int(end),int(i)])
            end=i+r.samplecnt
            a,b=max(0,i),min(n,end)
            if b>a:
                value=np.asarray(r.datasamples)
                assert value.dtype.kind=='i' and value.itemsize==4
                x[a:b]=value[a-i:b-i]
                written+=b-a
            count+=1
    assert end>=n and written==n-sum(b-a for a,b in gaps)
    return x,dict(channel=name,records=count,samples=written,max_header_offset_ns=err,
      raw_sha256=sha(path),gap_intervals=gaps,zero_filled_storage_sha256=hashlib.sha256(x.tobytes()).hexdigest())


def load(folder,day):
    files=inventory(folder,day)
    rows=[]
    inputs=[]
    start=None
    for i,(name,url,f) in enumerate(files):
        stamp0=url.split('start=')[1].split('&')[0]
        base=utc(stamp0+'+00:00')
        if start is None:start=base
        assert start==base and start.day==day and name==records.CHANNELS[i]
        if day==17:
            x,log=records.read(f,name,base.date().isoformat())
        else:
            x,log=partial(f,name,start)
        if day==17:
            ref=json.loads(records.OUT.read_bytes())['records'][i]
            assert log['counts_sha256']==ref['counts_sha256'] and log['channel']==ref['channel']
        rows.append(x)
        inputs.append(dict(url=url,**log))
    return np.stack(rows).reshape(2,3,-1),start,inputs


def project(data,target,offset,start,stop):
    """Centered regression via the three successive orthogonal directions."""
    a,b,c=data[:,start+offset:stop+99].astype(float)
    assert stop>start
    m=len(target)
    assert m==100-offset and len(a)==stop-start+m-1
    for u in (a,b,c):u-=u.mean()
    def roll(x):
        t=np.r_[0.,np.cumsum(x)]
        return t[m:]-t[:-m]
    def unit(x):return x/np.linalg.norm(x)
    y=unit(target-target.mean())
    ax,bx,cx=[np.correlate(u,y,mode='valid') for u in (a,b,c)]
    sa,sb,sc=roll(a),roll(b),roll(c)
    aa=roll(a*a)-sa*sa/m
    bb=roll(b*b)-sb*sb/m
    cc=roll(c*c)-sc*sc/m
    ab=roll(a*b)-sa*sb/m
    ac=roll(a*c)-sa*sc/m
    bc=roll(b*c)-sb*sc/m
    assert np.min(np.minimum.reduce([aa,bb,cc]))>1.e-6
    independent=np.stack([ax/np.sqrt(aa),bx/np.sqrt(bb),cx/np.sqrt(cc)])
    max_component=np.max(abs(independent),axis=0)
    # allow any direction, including those varying from one second to the next. A rotation is more constrained.
    b2=bb-ab*ab/aa
    assert np.min(b2/bb)>1.e-8
    c2=bc-ac*ab/aa
    c3=cc-ac*ac/aa-c2*c2/b2
    assert np.min(c3/cc)>1.e-8
    bx2=bx-ax*ab/aa
    cx3=cx-ax*ac/aa-bx2*c2/b2
    score=np.sqrt(ax*ax/aa+bx2*bx2/b2+cx3*cx3/c3)
    assert np.isfinite(score).all() and np.min(score-max_component)>-1.e-8 and score.max()<=1.+1.e-8
    return np.stack([max_component,score])


def series(data,target,metadata):
    n=data.shape[1]-99
    offset,y=target
    output=np.full((2,n),-1.)
    cuts=sorted({0,n}|{u for meta in metadata for a,b in meta.get('gap_intervals',[]) for u in [a-99,b]})
    segments=[]
    for start,stop in zip(cuts,cuts[1:]):
        keep=[i for i,t in enumerate(metadata) if all(stop+99<=a or start>=b for a,b in t.get('gap_intervals',[]))]
        segments.append(dict(first=start,after=stop,channels=keep))
        if len(keep)==3:
            for at in range(start,stop,BLOCK):
                output[:,at:min(at+BLOCK,stop)]=project(data,y,offset,at,min(at+BLOCK,stop))
        elif keep:
            # Short tails at which only a subset of components is available.
            for i in range(start,stop):
                z=data[keep,i+offset:i+100].astype(float)
                z-=z.mean(axis=1,keepdims=True)
                q=y-y.mean()
                q/=np.linalg.norm(q)
                weight=np.linalg.lstsq(z.T,q,rcond=None)[0]
                output[0,i]=np.max(abs(np.sum(z*q,axis=1))/np.linalg.norm(z,axis=1))
                output[1,i]=np.linalg.norm(np.sum(z*weight[:,None],axis=0))
    return output,segments


def verify(data,target,k,mode,expected,coverage):
    """Recompute matched seconds with a direct least squares fit to all samples."""
    offset,y=target
    z=y-y.mean()
    z/=np.linalg.norm(z)
    keep,=[s['channels'] for s in coverage if s['first']<=k<s['after']]
    x=data[keep,k+offset:k+100].astype(float)
    x-=x.mean(axis=1,keepdims=True)
    if mode==0:
        signed=np.sum(x*z,axis=1)/np.linalg.norm(x,axis=1)
        value=abs(signed).max()
        summary=dict(components=signed.tolist())
    else:
        w,_,rank,_=np.linalg.lstsq(x.T,z,rcond=None)
        assert rank==len(keep)
        value=np.linalg.norm(np.sum(x*w[:,None],axis=0))
        summary=dict(relative_weights=(w/np.linalg.norm(w)).tolist())
    assert abs(expected-value)<1.e-7,(expected,value,k)
    return dict(score=float(value),absolute_difference=float(abs(expected-value)),axes=keep,**summary)

def joint(scores,raw,targets,start,mode,segments,window=None,shift=0,tolerance=100):
    a,b=scores[:,mode]
    lo,hi=(0,len(a)) if window is None else window
    lo=max(0,lo)
    hi=min(len(a),hi,len(b)-shift)
    assert lo<hi
    best=(0,None)
    passed=0
    available=0
    for i in range(lo,hi,BLOCK):
        j=min(hi,i+BLOCK)
        left=max(0,i+shift-tolerance)
        right=min(j+shift+tolerance,len(b))
        upper=maximum_filter1d(b[left:right],size=2*tolerance+1,mode='constant',cval=-1)
        sub=np.minimum(a[i:j],upper[i+shift-left:j+shift-left])
        available+=int(np.sum(sub>=0))
        passed+=int(np.sum(sub>=.8))
        q=int(sub.argmax())
        if sub[q]>best[0]:
            u=i+q
            ix=max(0,u+shift-tolerance)
            v=ix+b[ix:min(len(b),u+shift+tolerance+1)].argmax()
            assert min(a[u],b[v])==sub[q]
            best=(float(sub[q]),[u,int(v)])
    q,times=best
    details=[dict(utc=stamp(start,t),**verify(raw[i],targets[i],t,mode,float(scores[i,mode,t]),segments[i])) for i,t in enumerate(times)]
    return dict(n_starts=hi-lo,complete=available,first=stamp(start,lo),last=stamp(start,hi-1),count_ge_08=passed,
                shift_s=shift/F,allow_s=tolerance/F,best=q,fit=details)


def events(day):
    nearby=json.loads((HERE/'orbit_edges.json').read_bytes())['tests'][-1]
    paper=json.loads((HERE/'orbit_screen.json').read_bytes())['vesuvius']
    if day==17:
        return [(s,'CSG1',o['orientation']) for o in paper['by_platform']['CSG1'] for s in [o['at']['utc']]]+[
            (row['utc'],craft,'RA') for craft,items in paper['first_generation'].items() for row in items]
    return [(r['utc'],r['satellite'],r['orientation']) for r in nearby['options'] if r['as_printed'] and r['shift']==day-17]


def diagnostics(day,metadata,raw,start,targets,labels,swap):
    pairs=[series(raw[i],targets[i],metadata[3*i:3*i+3]) for i in range(2)]
    scores=np.stack([t[0] for t in pairs])
    segments=[t[1] for t in pairs]
    coverage=events(day)
    assert len(coverage)==(7 if day==17 else 1)
    records={}
    for mode,label in enumerate(['component','mixture']):
        def test(**kwargs):return joint(scores,raw,targets,start,mode,segments,**kwargs)
        closest=[]
        for stamp0,craft,side in coverage:
            t=round((utc(stamp0)-start).total_seconds()*100)
            window=(t-9000,t+9001)
            main=test(window=window)
            shifted=test(window=window,shift=6000)
            assert main['n_starts']==shifted['n_starts']==18001
            closest.append(dict(crossing=stamp0,craft=craft,geometry=side,coincident=main,control=shifted))
        row=dict(closest=closest)
        if day in [17,18]:
            row.update(whole_day=test(),synchronous=test(tolerance=0),shifted=test(shift=6000))
        if day==17 and mode==0 and not swap:
            prev=json.loads(original.OUT.read_bytes())
            for k,s in [('whole_day','whole_day'),('synchronous','same_start'),('shifted','shifted_60s')]:
                assert abs(prev[s]['best']['smaller']-row[k]['best'])<1.e-6
        records[label]=row
        print(day,labels,label,round(max(q['coincident']['best'] for q in closest),6),
             round(row.get('whole_day',{}).get('best',-1),6),flush=True)
    return dict(traces=labels,records=records,segments=segments)


def run(folder):
    a=chart.read()
    targets=[original.trace(a,t)[:2] for t in ['21a','23']]
    result=dict(plan=PLAN,reference=records.OFFICIAL,
                inputs={p.name:sha(p) for p in [chart.IN,original.OUT,records.OUT,HERE/'orbit_edges.json',HERE/'orbit_screen.json']},
                tests={},notes=['January 18 has gaps in the original records. Exclude any component missing samples anywhere in the one-second window, even at its unused start. Report the eligible pair count separately. Never use imputed values.','At each start fit a different three-channel mixture per station. Each fit includes a free offset. Scores are maximized on the same data. No adjustment for receiver response.',
                'The two stations cover VCRE then VBKN. The switched assignment follows the interpretation with the station names reversed. Figures 21a and 23 provide the plotted blue curves.',
                'Every score is the smaller absolute correlation across the two stations. Search at 10 millisecond steps. With a one-second tolerance the time applies to the first station. Direct fits verify every reported pair.',
                'The sweep covers plotted shapes. A poor match does not exclude a different sensor response, information lost in a figure, a different station, date, signal transformation or timing model.'])
    for day in [14,19,17,18]:
        data,origin,metadata=load(folder,day)
        obj=dict(source=metadata,origin=stamp(origin,0),nominal=diagnostics(day,metadata,data,origin,targets,['21a','23'],False))
        if day==17:obj['reversed']=diagnostics(day,metadata,data,origin,targets[::-1],['23','21a'],True)
        result['tests'][str(day)]=obj
        del data
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    x=run(args.folder)
    if args.check:assert json.loads(OUT.read_bytes())==x
    else:
        with OUT.open('x') as stream:stream.write(json.dumps(x,separators=(',',':'),allow_nan=False)+'\n')
    print(sha(OUT))
