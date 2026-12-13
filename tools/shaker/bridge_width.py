"""Discriminate a fixed frequency from one selected by the averaging and differencing response.
https://github.com/kravtsovd/giza-radar-check/issues/20#issuecomment-7666724016
"""
from bridge_tandem import (entry,Path,np,dump,sha,read,argparse,PAIRS,SINGLES,STEP,WIDTH,
                         geometry,timing,mask,inputs,prepare,image,load_raw,histories)
from bridge_tandem_response import samples,point_response
from bridge_tandem_modes import FREQ,harmonic,ranks,phasors
import time

RULE=Path(__file__).with_name('bridge_width_plan.json')
WIDTHS=np.array(read(RULE)['width_ms'])
FIXED=1.655


def predicted(w):
    p=(np.sinc(w*FREQ)*np.sin(np.pi*STEP*FREQ))**2
    return float(FREQ[np.argmax(p)])


def verdict(f,t):
    f=np.asarray(f)
    assert f.shape[0]==len(WIDTHS)
    ref=np.array([predicted(w*.001) for w in WIDTHS]).reshape((len(WIDTHS),)+(1,)*(f.ndim-1))
    k=WIDTHS!=300
    x=abs(f-FIXED)[k]
    y=abs(f-ref)[k]
    def test(a,b):
        closer=np.sum(a<b-1.e-10,axis=0)
        within=np.sum(a<=1/np.ptp(t)+1.e-10,axis=0)
        mae=np.mean(a,axis=0)
        passes=(closer>=5)&(within>=4)&(mae<.5*np.mean(b,axis=0))
        return dict(n_prefer=closer,n_close=within,mean_error_hz=mae,passes=passes)
    return dict(fixed=test(x,y),filter=test(y,x))


def validate(d,clocks):
    pairs={}
    for s,which in [('202233U07','reference'),('202233U08','view')]:
        folder,c=entry(d,s)
        g=geometry(s,c)
        x=np.array(clocks[s[:6]][which])[2:-2]
        t=(x[1:]+x[:-1])/2
        hz=[]
        power=[]
        amp=[]
        for w in WIDTHS:
            delta=1. if which=='view' else 0.
            r=np.asarray([point_response(g,v,[0.,0.],delta,.001*w,FIXED)[0] for v in x])
            y=samples(r,x,c['metadata']['Grid/Row/KCtr'])
            p=harmonic(y,t,FREQ)
            hz.append(float(FREQ[p.argmax()]))
            power.append(float(p.max()))
            amp.append(float(abs(phasors(y,t,np.array([FIXED]))[0])))
            print(s,w,hz[-1],round(amp[-1],4),flush=True)
        q=verdict(hz,t)
        pairs[s]=dict(peak_Hz=hz,explained=power,amplitude_mm_s=amp,scores=q)
    ok=all(bool(rec['scores']['fixed']['passes']) for rec in pairs.values())
    dump(d/'bridge_width_check.json',dict(plan=sha(RULE.read_bytes()),cases=pairs,passed=ok))
    assert ok


def cube(spec,t):
    # avoid allocating observation by frequency by time. Preserve each control across the width sweep.
    v=spec.reshape(-1,65,len(t))
    f=np.array_split(FREQ,24)
    med=np.column_stack([np.median(harmonic(v,t,a),axis=0) for a in f])
    assert med.shape==(65,len(FREQ))
    cat=np.argmax(med,axis=-1)
    return dict(hz=FREQ[cat],best=med.max(axis=1),deck=med[0],
            translated=np.median(med[1:33],axis=0),matched=np.median(med[33:],axis=0))


def score(g,fft2,sites,x,w,k,known):
    if w==300:
        sig=known
        test=0.
    else:
        shape=sites.shape[:-1]
        p=sites.reshape(-1,2)
        u=np.empty((len(p),len(x)),np.complex128)
        test=0.
        for j,tc in enumerate(x):
            idx,active=mask(g,tc,.001*w)
            count=int(active.sum())
            r,err=image(fft2[:,idx]*active,idx,p,fft2.shape,j in (0,len(x)//2,len(x)-1))
            u[:,j]=r*(fft2.size/count)
            test=max(test,err)
        sig=u.reshape(*shape,len(x))
    assert np.all(np.isfinite(sig)) and sig.shape[-1]==len(x)
    data=cube(samples(sig,x,k),(x[:-1]+x[1:])/2)
    data.update(brute_force_relative_error=test)
    return data


def scan(d,group):
    pts=inputs(d)
    sched=timing(d)
    if group=='calibrate':
        validate(d,sched)
        return
    fit=read(d/'bridge_width_check.json')
    frozen=sha(RULE.read_bytes())
    assert fit['passed'] and frozen==fit['plan']
    desk={}
    cache=d/'width'
    cache.mkdir(exist_ok=True)
    for key in ['202233U07','202233U08','202058U07','202058U08',*SINGLES]:
        c=sched[key[:6] if key[:6] in PAIRS else key]
        if group=='main' and key[:6]!='202233':continue
        scene,raw,y=load_raw(d,key)
        g=geometry(key,scene)
        f=prepare(raw)
        original,bank=histories(d,key)
        track=pts[key]-[y,0]
        for mode in sorted(bank,key=lambda m:m=='utc'):
            x=np.array(c[mode])[2:-2]
            t=(x[:-1]+x[1:])/2
            data=[]
            for w in WIDTHS:
                p=cache/(key+'_'+mode+'_'+str(w)+'.json')
                if p.exists():
                    result=read(p)
                    assert result['plan']==frozen and result['input']==original['sha256']
                else:
                    result=score(g,f,track,x,w,original['wavenumber'],bank[mode][...,2:-2])
                    result.update(plan=frozen,input=original['sha256'])
                    dump(p,result)
                data.append(result)
                print(key,mode,w,round(predicted(.001*w),4),round(result['hz'][0],4),
                      round(result['best'][0],5),flush=True)
            h=np.array([r['hz'] for r in data])
            tests=verdict(h,t)
            target=verdict(h[:,0],t)
            stats={m:[int(u.sum()) for u in np.split(r['passes'][1:],2)] for m,r in tests.items()}
            desk[key+'_'+mode]=dict(time=t,summary=target,controls=stats,peak_hz=h,strength=[r['best'] for r in data],
              median_peak=[np.median(u,axis=1) for u in np.split(h[:,1:],2,axis=1)],
              curves=sha(b''.join((cache/(key+'_'+mode+'_'+str(w)+'.json')).read_bytes() for w in WIDTHS)))
            print('verdict',key,mode,target,stats,flush=True)
        del f,bank
    ok={m:bool(all(desk[k]['summary'][m]['passes'] for k in ['202233U07_reference','202233U08_view'])) for m in ['filter','fixed']}
    output=d/('bridge_width_'+group+'.json')
    dump(output,dict(width_ms=WIDTHS,predicted_hz=[predicted(w*.001) for w in WIDTHS],plan=frozen,decision=ok,scenes=desk))
    print('receipt',sha(output.read_bytes()),ok,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--group',choices=['calibrate','main','all'],required=True)
    args=p.parse_args()
    scan(args.folder,args.group)

