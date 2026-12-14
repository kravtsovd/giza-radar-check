"""Frozen midpoint decomposition of relative tracking.
https://github.com/kravtsovd/giza-radar-check/issues/3#issuecomment-7690307272
Run beside edges.py. Original products described in tools/replay/inputs.json.
"""
import edges as e
from edges import s,m,REPLAY,SEL,np,fft
import hashlib,json,sys,argparse
from pathlib import Path
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/3#issuecomment-7690307272'
KEYS=['full','edge','smooth','zero']

def separate(d):
    # keep mean complex texture fixed while assigning the change to either entering strips or the smooth taper.
    cr,fi=d['coarse'],d['fine']
    def ft(im):return fft.fft2(im[cr],axes=(1,2),workers=2)
    def pair(early,late):
        x,cc,off,_=m.pair((ft(early),early[fi]),late,ft(late),fi)
        return x,off
    records={k:[]for k in KEYS}
    stats=np.zeros((4,65))
    def norms(a):
        z=a[fi].astype('complex128')
        return np.sum(abs(z)**2,axis=(1,2))
    def im(w):return d['inverse'](w*d['spectrum'])
    for i,t in enumerate(d['data']['look_times']):
        h,hn=e.taper(d,t,'hann')
        now=im(h)
        inside=(abs((d['times']-t)/(d['scene'].T/4))<=1)
        if i>0:
            delta=now-prev
            mid=.5*(now+prev)
            edge=im(.08*(inside.astype('f')-prev_inside.astype('f')))
            direct=im(.92*(hn-prev_hn))
            smooth=delta-edge
            stats+=np.array([norms(z)for z in (delta,edge,smooth,smooth-direct)])
            records['full'].append(pair(prev,now))
            records['edge'].append(pair(mid-.5*edge,mid+.5*edge))
            records['smooth'].append(pair(mid-.5*smooth,mid+.5*smooth))
            records['zero'].append(pair(mid,mid))
        prev,prev_inside,prev_hn=now,inside,hn
    image={}
    for name,sl in [('center',slice(1)),('bank',slice(None))]:
        a,b,c,r=stats[:,sl].sum(axis=1)
        image[name]=dict(edge_change_share=float(b/a),smooth_change_share=float(c/a),
                     interference=float(1-(b+c)/a),hann_relative_error=float(np.sqrt(r/a)))
    return {k:tuple(map(np.array,zip(*rows)))for k,rows in records.items()},image

def inner(y,a,L):
    av=s.whiten(a,L)
    z=s.whiten(s.center(y[:,:33]),L)
    return np.sum(av.conj()*z,axis=0)/np.sqrt(s.norm2(av))

def determine(record,d):
    diff=record['full'][0]-d['data']['adjacent_shift'][:,SEL]
    assert np.abs(diff).max()<1e-4
    y={k:e.residual(a,d['spacing'])for k,(a,b)in record.items()}
    base=y['full']
    L=e.factors(base)
    a=s.center(np.exp(1j*d['data']['adjacent_along'][:,:33]*43/.48))
    power=d['power']
    Z={k:inner(obs,a,L) for k,obs in y.items()}
    res=dict(original_shift_max_difference=float(abs(diff).max()),modes={})
    for k,v in y.items():
        z=Z[k]/Z['full']
        fine=record[k][0]
        def contrast(a,b):
            aa=e.energy(a)
            bb=e.energy(b)
            return dict(energy_ratio=bb/aa,relative_difference_sq=e.energy(a-b)/aa,
                       correlation=e.phase(np.vdot(a,b)/np.sqrt(aa*bb)) if bb else None)
        measures=dict(original_noise_projection=e.phase(Z[k][0]),ratio=e.phase(z[0]),
                 ratios=[[float(x.real),float(x.imag)] for x in z],
                 center=contrast(base[:,0],v[:,0]),bank=contrast(base,v),max_shift_pixels=float(abs(fine).max()),
                 changed_coarse=int(np.any(record[k][1]!=0,axis=2).sum()))
        if k!='zero':
            measures['new_noise']=e.rankset(v,a,e.factors(v),power)[0]
            measures['original_noise']=e.rankset(v,a,L,power)[0]
        else:
            measures['reason']='No meaningful rank for numerical roundoff at exactly identical inputs.'
        res['modes'][k]=measures
    a1=(Z['edge']-Z['zero']+Z['full']-Z['smooth'])/2
    b1=(Z['smooth']-Z['zero']+Z['full']-Z['edge'])/2
    nonlin=Z['full']-Z['edge']-Z['smooth']+Z['zero']
    err=abs(Z['edge']/Z['full']-1)
    weak=abs(Z['smooth']/Z['full'])
    keep=(err<=.2)&(weak<=.2)
    res['split']=dict(edge=e.phase(a1[0]/Z['full'][0]),smooth=e.phase(b1[0]/Z['full'][0]),
        zero=e.phase(Z['zero'][0]/Z['full'][0]),nonlinear=e.phase(nonlin[0]/Z['full'][0]),
        central_edge_error=float(err[0]),central_smooth_amplitude=float(weak[0]),passes=bool(keep[0]),
        sites=np.flatnonzero(keep).tolist(),n_sites=int(keep.sum()),
        median_error=float(np.median(err)),median_smooth=float(np.median(weak)))
    assert np.max(abs(Z['full']-Z['zero']-a1-b1))<1e-10
    return res

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--cache',type=Path)
    args=p.parse_args()
    if args.cache:args.cache.mkdir(exist_ok=True)
    output=dict(plan=PLAN,design=e.PLAN,rows=[])
    for day in s.DATES:
        d=e.open_inputs(args.root,day)
        record,image=separate(d)
        d['scene'].f.close()
        if args.cache:
            extra={}
            for k,(shift,coarse) in record.items():
                extra[k+'_shift']=shift
                extra[k+'_coarse']=coarse
            np.savez_compressed(args.cache/(day+'-pairs.npz'),**extra)
        row=determine(record,d)
        row.update(day=day,raw_sha256=d['source']['input_sha256'],image=image)
        output['rows'].append(row)
        print(day,row['split'],flush=True)
        if len(output['rows'])==3:
            first,second=output['rows'][1:]
            output['passes_both']=first['split']['passes']and second['split']['passes']
            output['sites_both']=sorted(set(first['split']['sites'])&set(second['split']['sites']))
        args.out.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print(output['passes_both'],output['sites_both'],s.sha(args.out))

