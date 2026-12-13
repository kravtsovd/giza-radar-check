"""Frequency and spatial checks on the range test. No original rule is altered.
Registration https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7665420815
Prior comparison https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7665400908
"""
from pathlib import Path
from rf_models import (np,tukey,INDICES,COORD,TEST,TONE,support,x50,ice_clock,ice_plane,ICE_SHAPE,
        GLO_SHAPE,read,meta,echo2,glasgow_plane,SHAKER,synth,MODELS,HERE)
from rf_run import stamp,local,save
import rf_fit as engine
from scipy import fft
import time,argparse

Z=np.arange(1.25,50,.5)
T0=int(np.where(Z==TONE)[0][0])
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7665420815'
SIGNAL_PATHS=('drive2','drive3','added','field')
COLUMNS=['index','margin','flag','both_positive','low','high','pooled','beta','best_alternative','position_boundary','center_dB']

def provenance(folder):
    files={k:support.digest(folder/(k+'.json')) for k in SIGNAL_PATHS}
    for k in SIGNAL_PATHS:assert read(folder/(k+'.json'))['source_stamp']==stamp()
    return dict(plan=PLAN,previous=files,code=support.digest(Path(__file__)))

def bands(p,space):
    spec=dict(p)
    keep=spec['slices']['train']
    i,j=np.where(keep)[0][[0,-1]]
    selected=np.arange(len(keep))
    spec['slices']=dict(train=keep,low=selected<i-space,high=selected>j+space)
    if space==1:
        for k,v in spec['slices'].items():assert np.array_equal(v,p['slices'][k])
    return spec

def window(x,spec,alpha):
    n,m=spec['shape']
    assert x.shape[1:]==(n,m)
    field=x*tukey(n,alpha)[None,:,None]*tukey(m,alpha)[None,None,:]
    y=fft.fftshift(fft.fft2(fft.ifftshift(field,axes=(1,2)),workers=1),axes=(1,2))
    return y[(slice(None),*spec['mask'])]

def observation(x,spec,alpha):
    return engine.demodulate(window(x,spec,alpha),spec)

def freq(p,z):
    # transform each line with exactly the original clock. Only the evaluation rate and flank rates change.
    out=dict(p)
    rates=p['rates'][1]/TONE*np.array([z-.5,z,z+.5])
    out['rates']=rates
    out['models']={}
    for name,(theta,w) in p['models'].items():
        j={'lower':0,'upper':2}.get(name,1)
        out['models'][name]=(theta*(rates[j]/p['rates'][j]),w)
    return out

def compact(k,r,delta,power):
    a=engine.rate(r)
    b=r['motion']
    return [int(k),float(a['score']),int(a['call']),int(min(b[5:7])>0),
        *map(float,b[5:8]),float(b[0]),a['alternative'],int(max(abs(delta))==.5),float(power)]

def score(ob,spec,model,idx,quality):
    z,offset=ob
    fits,_,_=engine.readout(z,spec,model)
    error=engine.independent(z[0],spec,fits[0])
    rows=[compact(k,row,d,q) for k,row,d,q in zip(idx,fits,offset,quality,strict=True)]
    return rows,error

def clocks(p,alpha,gap):
    m=np.where(p['slices']['train'])[0]
    q=np.where(p['slices']['low']|p['slices']['high'])[0]
    distance=np.min(abs(m[:,None]-q))
    assert distance==gap+1
    t=tukey(p['shape'][0],alpha)
    def corr(w):
        return float(abs(np.fft.fft(w)[distance]/w.sum()))
    return dict(counts=[int(x.sum()) for x in p['slices'].values()],adjacent_bins=int(distance),
           leakage=corr(t),noise_correlation=corr(t*t))

def drive(d,source,alpha,gap):
    rows=[]
    for i in (2,3):
        published=read(source/f'drive{i}.json')
        assert support.digest(d/f't{i}.npy')==published['source']
        assert support.digest(d/f't{i}.xml')==published['metadata']
        origin=np.array(read(d/f't{i}.json')['origin'])
        pts=np.array([q['global_rc'] for q in published['records']])-origin
        image=np.load(d/f't{i}.npy',allow_pickle=False)
        z=meta((d/f't{i}.xml').read_bytes())
        q=next(r for r in read(SHAKER/'echo_plan.json')['tests'] if r['trial']==i)
        p=bands(glasgow_plane(z,echo2.layout(z,q)),gap)
        dr,da=np.array(GLO_SHAPE)//2
        chips=np.stack([image[r-dr:r+dr+1,a-da:a+da+1] for r,a in pts]).astype(complex)
        quality=[local(b)[1] for b in chips]
        group,error=score(observation(chips,p,alpha),p,engine.bank(p),range(33),quality)
        rows.append(dict(trial=i,grid=clocks(p,alpha,gap),sites=group,direct=error))
    return rows

def chips(sc,ofs,adds=None):
    fields=[]
    idx=[]
    quality=[]
    for k in INDICES:
        block=support.tile(sc,ofs,ICE_SHAPE[1],ICE_SHAPE[0],int(k))[0].T
        fields.append(block)
        idx.append(k)
        quality.append(local(block)[1])
    if adds:
        ref=fields[TEST-128]
        energy=local(ref)[0]
        for name,value in adds.items():
            for power in (10,20,30):
                x=ref+value*np.sqrt(energy*10**(power/10))
                fields.append(x)
                idx.append(TEST)
                quality.append(local(x)[1])
    return np.array(fields),idx,quality

def edge(sc,g,p,alpha,gap,d,source):
    result=drive(d,source,alpha,gap)
    modified=bands(p,gap)
    model=engine.bank(modified)
    adds=synth(g)
    rows=[]
    for offset in COORD.tolist():
        fields,index,power=chips(sc,offset,adds)
        ob=observation(fields,modified,alpha)
        report,err=score(ob,modified,model,index,power)
        rows.append(dict(offset=offset,sites=report[:21],added=report[21:],direct=err))
    return dict(taper=alpha,gap=gap,drives=result,grid=clocks(modified,alpha,gap),
            sites=rows,added_order=[[m,v] for m in adds for v in [10,20,30]])

def neighborhood(sc,p):
    r,a=np.array(ICE_SHAPE)//2
    center,_=support.tile(sc,0,2*a+7,2*r+7,145)
    x=center.T
    offsets=[[i-3,j-3] for i in range(7) for j in range(7)]
    fields=np.array([x[i+3:i+4+2*r,j+3:j+4+2*a] for i,j in offsets])
    power=[local(v)[1] for v in fields]
    ob=observation(fields,p,.33)
    out=[]
    for z in (12.75,13.25,13.75):
        spec=freq(p,z)
        report,err=score(ob,spec,engine.bank(spec),range(49),power)
        out.append(dict(label=z,sites=report,direct=err))
    return dict(grid=offsets,results=out)

def reduce0(rows):
    peak=max(rows,key=lambda q:q[1])
    return [peak[0],*peak[1:4],sum(q[2] for q in rows),sum(q[2]*q[3] for q in rows),sum(q[2]*q[9] for q in rows)]

def sweep(sc,p,source,out,tag):
    original=read(source/'field.json')['strips']
    # Each small batch gets saved immediately. The two flank models remain at their specified frequencies.
    for batch,start in enumerate(range(0,33,3)):
        dest=out/('sweep%02d.json'%batch)
        if dest.exists():
            assert read(dest)['stamp']==tag
            print('cached',batch,flush=True)
            continue
        offsets=COORD[start:start+3].tolist()
        buf=[chips(sc,k) for k in offsets]
        fields=np.concatenate([b[0] for b in buf])
        idx=np.concatenate([b[1] for b in buf])
        power=np.concatenate([b[2] for b in buf])
        ob=observation(fields,p,.33)
        del buf,fields
        rows=[]
        largest=0.
        since=time.monotonic()
        for label in Z.tolist():
            spec=freq(p,label)
            report,err=score(ob,spec,engine.bank(spec),idx,power)
            largest=max(largest,err)
            row=[]
            for i in range(3):
                subset=report[i*21:(i+1)*21]
                assert [r[0] for r in subset]==INDICES.tolist()
                if label==13.25:
                    refs=original[start+i]['records']
                    for a,b in zip(subset,refs):
                        assert abs(a[1]-b['score'])<1.e-11 and a[2]==int(b['call']) and a[8]==b['alternative']
                stats=reduce0(subset)
                # Every site's margin is stored to 12 decimal places. Flags, high precision max and endpoint tests are separate.
                row.append([stats,[round(r[1],12) for r in subset],sum(r[2]<<n for n,r in enumerate(subset)),
                            sum(r[3]<<n for n,r in enumerate(subset)),sum(r[9]<<n for n,r in enumerate(subset))])
            rows.append(row)
        print('sweep',offsets,'seconds',round(time.monotonic()-since,2),'qa',largest,flush=True)
        save(dest,dict(stamp=tag,shifts=offsets,labels=Z.tolist(),direct=largest,results=rows))
        del ob

def main(args):
    tag=provenance(args.source)
    sc=x50.scene(args.iceye,True)
    out=args.out
    out.mkdir(exist_ok=True)
    try:
        g=ice_clock(sc)
        p=ice_plane(g)
        if not (out/'diagnostics.json').exists():
            results=[edge(sc,g,p,alpha,4,args.shaker,args.source) for alpha in (.33,0.)]
            vicinity=neighborhood(sc,p)
            assert tag==provenance(args.source)
            save(out/'diagnostics.json',dict(stamp=tag,columns=COLUMNS,
                baseline_clock=clocks(p,.33,1),vicinity=vicinity,variants=results))
        else:assert read(out/'diagnostics.json')['stamp']==tag
        sweep(sc,p,args.source,out,tag)
    finally:sc.f.close()
    assert tag==provenance(args.source)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for part in ('out','iceye','shaker','source'):parser.add_argument('--'+part,type=Path,required=True)
    main(parser.parse_args())
