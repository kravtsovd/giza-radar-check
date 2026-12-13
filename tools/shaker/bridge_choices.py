"""Select an alignment estimator only on T2. Evaluate its transfers without fitting a clock or amplitude.
Protocol https://github.com/kravtsovd/giza-radar-check/issues/18#issuecomment-7665999700
"""
from bridge_primary import (np,Path,argparse,source,sites,selected_rows,spec,schedule,extract,ifft_check,lag,
                            relative,against_dots,wave_score,read_curves,read,sha,dump,product,FEATURED,PLAN,RECIPE)
from bridge_signal import CROPS,HERE
from bridge_conference import retrieve


def recipes():
    keys=('grids','support','windows','offsets','signs','direction','intensity','correlation','precision')
    return [dict(zip(keys,t)) for t in product(*(PLAN['diagnostics'][k] for k in keys))]


def angles(z,pts,design):
    # Reuse the Fourier sums but preserve the ordering of the registered menu.
    keys=np.unique(pts[:,0])
    cr={}
    samples={}
    waves={}
    for r in design:
        crop=r['grids']
        offset=r['offsets']=='registered'
        support=r['support']
        mode=r['windows']
        if (crop,offset) not in cr:
            rows=selected_rows(z,keys,offset)
            cr[crop,offset]=spec(rows,crop,offset)
        ident=(crop,offset,support,mode)
        if ident not in samples:
            s=cr[crop,offset]
            starts,w=schedule(CROPS[crop][1],support=support,mode=mode)
            v=extract(s,pts,keys,crop,starts,w)
            ifft_check(s,v,pts,keys,crop,starts,w)
            samples[ident]=v
        work=ident+(r['correlation'],r['intensity'])
        if work not in waves:
            waves[work]=lag(samples[ident],r['correlation'],1 if r['intensity']=='amplitude' else 2)
        angle=waves[work][int(r['precision']=='quadratic')]
        if r['direction']=='reversed':angle=angle[:,::-1]
        yield relative(angle,-1.95 if r['signs']=='minus' else 1.95)


def fit(d,src):
    n=sites(d)['nominal']
    q=read_curves(src,20)[0][0]
    des=recipes()
    assert len(des)==2304
    candidates=angles(source(d)[0],np.array([n['T2']]),des)
    metrics=[wave_score(v[0],q[1][:,1]) for v in candidates]
    k=min(range(len(metrics)),key=lambda i:metrics[i]['nrmse'])
    record=dict(site='T2',procedure=sha(RECIPE.read_bytes()),selected=des[k],index=k,measurement=metrics[k],
        trials=len(metrics),passed=sum(v['passed'] for v in metrics),
        best_corr=max(v['corr'] for v in metrics if v['corr'] is not None))
    dump(d/'selection.json',record)
    dump(d/'fit_rows.json',metrics)
    print(record)
    print(sha((d/'selection.json').read_bytes()))


def trial(d,src,digest):
    lock=d/'selection.json'
    assert sha(lock.read_bytes())==digest
    win=read(lock)
    assert win['procedure']==sha(RECIPE.read_bytes()) and win['selected']==recipes()[win['index']]
    n=sites(d)['nominal']
    chosen=win['selected']
    v=next(angles(source(d)[0],np.array([n[k] for k in FEATURED]),[chosen]))
    curves,_=read_curves(src,20)
    report={a:against_dots(row,r) for a,row,r in zip(FEATURED,v,curves)}
    assert abs(report['T2']['nrmse']-win['measurement']['nrmse'])<1.e-6
    print([(k,q['corr'],q['nrmse'],q['passed']) for k,q in report.items()])
    dump(d/'transfer.json',dict(selection=digest,sites=report,passed=all(report[k]['passed'] for k in FEATURED[1:])))


def conference(d,src):
    loc=sites(d)
    z,info=source(d)
    examples=retrieve(src)
    names=PLAN['groups']['conference']+PLAN['groups']['bright']
    places=np.array([loc['nominal'][k] for k in names])
    rows=np.unique(places[:,0])
    s=spec(selected_rows(z,rows,True),'native',True)
    mm=1000*.195*7716/764700
    tests=[]
    for i,(p,ground,_,_) in enumerate(examples):
        n=len(p)
        pair=places[[i,i+4]]
        for guess,frac in [('as_printed_time',.271/9.252),('journal_time',.271/7.5),('overlap',0)]:
            start,w=schedule(s.shape[1],ns=n,frac=frac,overlap=[.2,.17,.2,.18][i],
                             mode='overlap' if not frac else 'fraction')
            u=extract(s,pair,rows,'native',start,w)
            ifft_check(s,u,pair,rows,'native',start,w)
            dx=lag(u,'circular')[1]
            for j,sign in product(range(2),(-1,1)):
                v=relative(dx[j],mm*sign)
                k=int(np.argmax(abs(np.fft.rfft(v*np.hamming(n)))))
                fs=(n-1)/np.ptp(p[:,0])
                tests.append(dict(location=names[i+4*j],shift_sign=sign,rate=float(fs),count=n,
                                   velocity=wave_score(v,p[:,1]),peak=k,frequency=float(k*fs/n),width=w,clock=guess))
    print('EVACES',len(tests),'passes',sum(k['velocity']['passed'] for k in tests))
    dump(d/'older.json',dict(pixel_mm_s=mm,tests=tests))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--sources',type=Path,required=True)
    p.add_argument('phase',choices=('train','transfer','older'))
    p.add_argument('--digest',default='')
    q=p.parse_args()
    if q.phase=='train':fit(q.folder,q.sources)
    if q.phase=='transfer':trial(q.folder,q.sources,q.digest)
    if q.phase=='older':conference(q.folder,q.sources)
