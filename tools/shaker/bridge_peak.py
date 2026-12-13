"""Post-read resolution check. Keep the original success rule on the 0.005 Hz grid.
https://github.com/kravtsovd/giza-radar-check/issues/18#issuecomment-7666105499
"""
from bridge_strip import (np,Path,argparse,read,dump,sha,FREQUENCY,FREQS,harmonic,read_curves)


def refine(x,t,around):
    # the median can form cusps between grid samples. Avoid fitting it with a parabola.
    y=np.asarray(x).reshape(-1,len(t))
    result=[]
    for c in around:
        freq=np.arange(max(round(1.e5*c)-1500,25000),min(round(1.e5*c)+1500,205000)+1)/1.e5
        z=np.concatenate([np.median(harmonic(y,t,freq[i:i+80]),axis=0) for i in range(0,len(freq),80)])
        imax=int(z.argmax())
        result.append(dict(center=c,frequency=float(freq[imax]),value=float(z[imax])))
    bound=FREQUENCY+1/7.50
    return dict(local=result,upper_limit=bound,at_limit=float(np.median(harmonic(y,t,[bound]))))


def run(d,src):
    base=read(d/'transect.json')
    with np.load(d/'bridge_dense.npz',allow_pickle=False) as a:
        tt=a['seconds']
        dots=read_curves(src,20)[0][0][1][:,0]
        data={}
        for name,y,t in [('original',a['azimuth'][:,:,0],dots),('polar',a['azimuth'][:,:,0],tt),
                       ('phase',a['phase'][:,:,0],(tt[:-1]+tt[1:])*.5)]:
            expected=np.array(base[name]['median_curve'])
            curve=np.median(harmonic(y,t,FREQS),axis=(0,1))
            assert max(abs(expected-curve))<1.e-10
            top=(curve>=np.r_[-1.,curve[:-1]])&(curve>=np.r_[curve[1:],-1.])
            above=np.where(top)[0]
            chosen=[]
            for j in above[np.argsort(-curve[above],kind='stable')]:
                if all(abs(FREQS[j]-g)>.03 for g in chosen):chosen.append(FREQS[j])
                if len(chosen)==3:break
            data[name]=refine(y,t,chosen)
            print(name,data[name],flush=True)
    dump(d/'bridge_peak.json',dict(basis=sha((d/'transect.json').read_bytes()),resolution_hz=1.e-5,
          note='Local search at and around three strongest separated grid maxima. No claim of physical resolution.',groups=data))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--sources',type=Path,required=True)
    q=p.parse_args()
    run(q.folder,q.sources)

