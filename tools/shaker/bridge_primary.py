"""Score the fixed reconstruction and its comparison sites.
Protocol https://github.com/kravtsovd/giza-radar-check/issues/18#issuecomment-7665999700
The two known sensor peaks are read separately in bridge_plots.py and bridge_conference.py.
"""
from bridge_signal import (argparse,np,Path,PLAN,RECIPE,WIDTH,read,sha,dump,sites,source,selected_rows,
                          spec,extract,ifft_check,schedule,lag,timing,relative)
from bridge_plots import read_curves,sinc_eval,common,scores,rms,correlation
from bridge_conference import retrieve
from itertools import product

FREQUENCY=1.771
FREQS=np.arange(250,2051,5)/1000
PRIMARY=PLAN['groups']['thesis']
FEATURED=PLAN['groups']['featured']
BANKS=PLAN['controls']


def coordinates(loc,names):
    # treat each shifted copy as one group rather than 320 unrelated places.
    target=np.array([loc['nominal'][k] for k in names])
    shifts=np.array(loc['off_structure_az_shifts'])
    offset=target[:,None,:]+np.c_[0*shifts,shifts][None,:,:]
    sets=[target[:,None,:],offset]+[np.array([loc[book][k] for k in names]) for book in ('matches','remote')]
    return np.concatenate(sets,axis=1)


def wave_score(v,radar):
    x=radar-radar.mean()
    den=rms(x)
    cor=correlation(v,x) if np.std(v)>1.e-12 else None
    err=rms(v-x)/den
    return dict(corr=cor,nrmse=err,rmse=rms(v-x),rms_ratio=rms(v)/den,
                passed=bool(cor is not None and cor>=.95 and err<=.10))


def against_dots(v,q):
    pt,raw,blue,ground,_=q
    n=len(raw)
    out=wave_score(v,raw[:,1])
    t=np.linspace(raw[0,0],raw[-1,0],20*n)
    values=sinc_eval(v,np.linspace(0,n-1,len(t)))
    t,x,y=common(ground[:,0],ground[:,1],t,values)
    if np.std(y)>1.e-12:
        out['sensor']=scores(t,x,y,(n-1)/np.ptp(raw[:,0]))
    return out


def harmonic(v,t,f):
    a=np.asarray(v)
    a=a-a.mean(axis=-1,keepdims=True)
    phi=2*np.pi*np.atleast_1d(f)[:,None]*t[None,:]
    design=np.stack([np.sin(phi),np.cos(phi)],axis=-1)
    design-=design.mean(axis=1,keepdims=True)
    q,r=np.linalg.qr(design)
    assert abs(r[:,[0,1],[0,1]]).min()>1.e-5
    u=np.sum(np.einsum('...j,kjl->...kl',a,q)**2,axis=-1)
    den=np.sum(a*a,axis=-1,keepdims=True)
    return np.divide(u,den,out=np.zeros_like(u),where=den>1.e-20)


def signals(v,t):
    by=harmonic(v,t,FREQS)
    point=harmonic(v,t,[FREQUENCY])[...,0]
    peak=FREQS[by.argmax(axis=-1)]
    return dict(fixed=point,peak_hz=peak,maximum=by.max(axis=-1),near=(abs(peak-FREQUENCY)<=1/7.5))


def grouped(outputs):
    m=outputs['fixed']
    best=outputs['maximum']
    near=outputs['near']
    result=dict(sites=len(m),median=float(np.median(m[:,0])),controls={},hits=int(near[:,0].sum()),
                median_maximum=float(np.median(best[:,0])))
    for j,book in enumerate(BANKS):
        sl=slice(1+32*j,33+32*j)
        vals=np.median(m[:,sl],axis=0)
        vals_max=np.median(best[:,sl],axis=0)
        result['controls'][book]=dict(count=len(vals),medians=vals,wins=int((vals<result['median']).sum()),
              peak_medians=vals_max,peak_wins=int((vals_max<result['median_maximum']).sum()),near_counts=near[:,sl].sum(axis=0))
    return result


def subset(r,idx):
    return {k:v[idx] for k,v in r.items()}


def evaluate(values,t):
    result=signals(values,t)
    out=dict(points={},comparisons={})
    for family in ('thesis','other','featured'):
        ix=[PRIMARY.index(k) for k in PLAN['groups'][family]]
        out['comparisons'][family]=grouped(subset(result,ix))
    all10=out['comparisons']['thesis']
    out['passes']=bool(all10['hits']>=6 and out['comparisons']['other']['hits']>=4 and
                       all(c['wins']>=31 for c in all10['controls'].values()))
    for i,name in enumerate(PRIMARY):
        q={k:v[i,0].item() for k,v in result.items()}
        q['wins']=[int(np.sum(row<q['fixed'])) for row in np.split(result['fixed'][i,1:],3)]
        out['points'][name]=q
    return out


def report(e):
    m=e['comparisons']['thesis']
    print('Fixed',round(m['median'],5),'peaks',m['hits'],e['comparisons']['other']['hits'],
          'wins',[k['wins'] for k in m['controls'].values()],'pass',e['passes'],flush=True)


def run(d,src):
    loc=sites(d)
    z,info=source(d)
    targets=coordinates(loc,PRIMARY)
    addresses=targets.reshape(-1,2)
    nominal=targets[:,0]
    shifts=np.array(list(product([-1,0,1],range(-3,4))))
    sensitivity=(nominal[:,None,:]+shifts[None,:,:]).reshape(-1,2)
    pts=np.vstack([addresses,sensitivity])
    unique,inds=np.unique(pts,axis=0,return_inverse=True)
    rows=np.unique(unique[:,0])
    data=selected_rows(z,rows,True)
    s=spec(data,'native',True)
    del data
    starts,w=schedule(WIDTH)
    sub=extract(s,unique,rows,'native',starts,w)
    error=ifft_check(s,sub,unique,rows,'native',starts,w)
    del s
    dx=lag(sub,'circular')[1]
    assert abs(dx[:,15]).max()<1.e-6
    v=relative(dx)[inds]
    bank=v[:len(addresses)].reshape(10,97,-1)
    variants=v[len(addresses):].reshape(10,len(shifts),-1)
    assert np.array_equal(variants[:,10,:],bank[:,0,:])
    waves,_=read_curves(src,20)
    t=waves[0][1][:,0]
    clocks={'dots':t,**timing(info,starts,w,WIDTH)}
    checks={k:against_dots(bank[PRIMARY.index(k),0],q) for k,q in zip(FEATURED,waves)}
    comparisons={}
    for code,tt in clocks.items():
        comparisons[code]=evaluate(bank,tt)
        print(code,end=' ')
        report(comparisons[code])
    around=signals(variants,t)
    sensitivity_results={}
    for i,k in enumerate(FEATURED):
        print(k,checks[k])
        q=waves[i]
        idx=PRIMARY.index(k)
        sensitivity_results[k]=[wave_score(variants[idx,n],q[1][:,1]) for n in range(len(shifts))]
    out=dict(protocol=sha(RECIPE.read_bytes()),observations=int(len(unique)),ifft_error=error,starts=starts,width=w,
             clocks=clocks,centres=nominal,reference_lag_error=float(abs(dx[:,15]).max()),checks=checks,
             matches=all(x['passed'] for x in checks.values()),comparisons=comparisons,
             offsets=shifts,perturbations=around,neighbor_scores=sensitivity_results)
    np.save(d/'bridge_primary.npy',bank,allow_pickle=False)
    dump(d/'primary.json',out)
    print('result',sha((d/'primary.json').read_bytes()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--sources',type=Path,required=True)
    o=p.parse_args()
    run(o.folder,o.sources)
