"""Does a candidate mode shape match the spatial phases of many pixels?
https://github.com/kravtsovd/giza-radar-check/issues/18#issuecomment-7666213734
Controls use the very same station positions, signs and frequency search.
"""
from bridge_polar import (np,Path,argparse,read,dump,sha,sites,samples,evaluate,harmonic,PLAN,CENTERS)
from bridge_primary import evaluate as marked_spots
from bridge_primary import FREQS
SHAPES=dict(bend=1.566,twist=1.825)
FINE=np.arange(-125,126,5)*.001


def template(x,name):
    anchors=np.array([0,20.4,42.1,64.,85.9,107.6,128])
    bends=np.array([0,1.,1.,.3,1.,1.,0])
    torsion=np.array([0,1.,-1.,0.,1.,-1.,0])
    assert x.ndim==2 and x.shape[1]==2
    if name=='bend':
        return np.interp(x,anchors,bends)
    assert name=='twist'
    return np.interp(x,anchors,torsion)*np.array([1.,-1.])


def phasors(y,t,freq):
    # unknown time zero is one common angle, not a free sign per sensor.
    t=t-np.mean(t)
    phase=2*np.pi*freq[:,None]*t
    a=np.stack([0*phase+1,np.cos(phase),np.sin(phase)],axis=-1)
    b=np.linalg.pinv(a)
    assert np.max(abs(np.einsum('kij,kjl->kil',b,a)-np.eye(3)[None]))<1.e-10
    w=b[:,1,:]-1j*b[:,2,:]
    return np.einsum('...j,kj->...k',y,w)


def signed(u,shape):
    z=np.divide(u,abs(u),out=np.zeros_like(u),where=abs(u)>1.e-12)
    s=np.einsum('abck,ab->ck',z,shape)
    norm=np.sum(shape*shape)*np.sum(abs(z)**2,axis=(0,1))
    return np.divide(abs(s)**2,norm,out=np.zeros_like(norm),where=norm>1.e-20)


def compare(v,c,freq,search):
    idx=int(v[0].argmax()) if search else len(FINE)//2
    a=v.max(axis=1) if search else v[:,idx]
    assert abs(a[0]-v[0,idx])<1.e-15
    other=float(c[0].max() if search else c[0,idx])
    controls=[dict(wins=int(np.sum(group<a[0])),median=float(np.median(group)),maximum=float(group.max()))
              for group in np.split(a[1:],2)]
    return dict(value=float(a[0]),frequency=float(freq[idx]),rival=float(other),controls=controls,
                passes=bool(all(q['wins']>=31 for q in controls) and a[0]>other))


def shape_scores(y,t,axis):
    out={}
    for name,hz in SHAPES.items():
        freq=hz+FINE
        u=phasors(y,t,freq)
        other='bend' if name=='twist' else 'twist'
        effects=[]
        for d in [0.,-5.,5.]:
            shape=template(axis-d,name)
            rival=template(axis-d,other)
            a=signed(u,shape)
            b=signed(u,rival)
            f=compare(a,b,freq,False)
            g=compare(a,b,freq,True)
            effects.append(dict(midpoint_offset_m=d,fixed=f,search=g,passes=f['passes'] and g['passes']))
        out[name]=dict(estimates=effects,passes=effects[0]['passes'])
        print(name,effects[0],flush=True)
    return out


def upper(y,t,original):
    high=np.arange(2055,2451,5)/1000
    x=y.reshape(-1,y.shape[2],len(t))
    g=np.concatenate([harmonic(x[i:i+36],t,high) for i in range(0,len(x),36)])
    curve=np.median(g,axis=0)
    groups=curve.max(axis=1)
    old=original['groups']['combined']
    new=np.maximum(groups,np.r_[old['peak'],original['control_maximum']])
    new_f=high[curve[0].argmax()] if groups[0]>old['peak'] else old['frequency']
    return dict(frequencies=high,median=curve[0],best_high=groups[0],top_hz=new_f,top_score=new[0],
                wins=[int(np.sum(q<new[0])) for q in np.split(new[1:],2)])


def run(d):
    rec,sites2,nominal,series=samples(d)
    proj=np.array(rec['geometry']['project'])
    ref=np.array(sites(d)['nominal']['E4'])
    offsets=np.einsum('...j,kj->...k',sites2[:,:,0]-ref,proj)
    x=64+offsets[:,:,0]
    assert x.min()>0 and x.max()<128.
    tm=(CENTERS[:-1]+CENTERS[1:])*.5
    output=dict(plan=sha(PLAN.read_bytes()),windows=sha((d/'bridge_windows.json').read_bytes()),
                span_m=[float(x.min()),float(x.max())],stations=x,reference=ref,frequencies=FREQS)
    for name,t in [('phase',tm),('azimuth',CENTERS)]:
        y,marked=series[name]
        base=evaluate(y,t,True)
        new=upper(y,t,base)
        print(name,'extended',new['top_hz'],new['wins'])
        pts=marked_spots(marked,t)
        amps=np.std(y[:,:,0],axis=-1)
        band=np.quantile(amps,[.1,.5,.9],axis=0)
        output[name]=dict(assessment=base,expanded=new,marks=pts,rms_quantiles=band)
        if name=='phase':
            output[name]['shapes']=shape_scores(y,t,x)
    dump(d/'bridge_modes.json',output)
    print('receipt',sha((d/'bridge_modes.json').read_bytes()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    q=p.parse_args()
    run(q.folder)

