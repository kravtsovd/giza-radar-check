"""Independently convolve the whole azimuth interval and audit the centroid scan.
https://github.com/kravtsovd/giza-radar-check/issues/4#issuecomment-7693194331
Uses the same public input readers and filter prototype as centroid.py.
"""
from centroid import (np,si,read,layout,Path,source_files,sha,dump,argparse,signal,
                      rate,setup,history,extended,TAU)
from time import sleep

def check(base,trial,src):
    x,z,j=source_files(base,src)
    p=np.asarray(trial['location'])-j['origin']
    g=layout(z,dict(radial_rms_mm=0))
    ka=rate(base/f"t{src['test']}.xml",z)
    border=max(max(b['positive_offsets'])for b in trial['runs'].values())
    ext,tmp,rec=extended(base,x.T,np.vstack([p-[0,border],p+[0,border]]),j,src,extra=64)
    assert all(a['sha256']==b['sha256'] for a,b in zip(rec,trial['extra'],strict=True))
    pt=tmp[:len(p)]+[0,border]
    errors=[]
    rows=[]
    for k,prev in trial['runs'].items():
        h,fc,t,m=setup(g,ka,int(k))
        f=np.array(prev['frequencies'])
        shifts=np.array(prev['positive_offsets'])
        assert np.array_equal(np.rint(abs(g['gradient'])*f/g['spacing']),shifts)
        s=max(shifts)
        half=len(h)//2
        n=np.arange(-s-half-2,s+half+2)
        # avoid the direct tap matrix and the scan lookup by keeping every spatial output.
        down=np.exp(-1j*TAU*np.outer(fc,n))
        w=np.outer(f,t)*TAU
        C=np.cos(w)
        S=np.sin(w)
        before=len(errors)
        checks={}
        for r,c in pt:
            y=ext[r-1:r+2,c+n].astype(complex)
            part=y[None]*down[:,None,:]
            filt=signal.fftconvolve(part,h[None,None],axes=(-1,),mode='valid')
            products=(filt[:,:,1:]*filt[:,:,:-1].conj()).sum(1)
            cycles=np.angle(products[:,:-2]+products[:,1:-1]+products[:,2:])/TAU
            a=cycles-cycles.mean(0)
            q=np.einsum('ft,tc->fc',C,a)**2+np.einsum('ft,tc->fc',S,a)**2
            q=q/q.sum(0)
            for method,pick in [('predicted',shifts),('reversed_offsets',shifts[::-1])]:
                candidates=[min(v[s-i],v[s+i])for i,v in zip(pick,q)]
                checks.setdefault(method,[]).append(candidates)
        for method,items in checks.items():
            v=np.array(items)
            errors.append(np.max(abs(v-prev[method]['score'])))
            errors.append(np.max(abs(f[v.argmax(1)]-prev[method]['peak_hz'])))
            assert sum(v.max(1)[0]>v.max(1)[1:])==prev[method]['beat']
        rows.append(dict(looks=int(k),frequency_bins=len(f),sites=len(pt),
            geometry_maps=2,largest_difference=max(errors[before:])))
        sleep(.15)
    assert max(errors)<1.e-8
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--forecast',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    _,_,src=si.config(args.folder)
    original=read(args.forecast)
    checks={}
    for i,tr in original['trials'].items():
        checks[i]=check(args.folder,tr,src[int(i)])
        print(i,checks[i])
    dump(args.out,dict(scan_sha256=sha(args.forecast.read_bytes()),comparisons=checks))

if __name__=='__main__':
    main()

