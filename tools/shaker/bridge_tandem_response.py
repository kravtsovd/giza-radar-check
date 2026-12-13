"""Can the two proposed time maps discriminate stationary and moving points?
https://github.com/kravtsovd/giza-radar-check/issues/20#issuecomment-7666603524
Responses of point targets on the published SICD grids. No measured signals are read.
"""
from bridge_crossing import Path,np,dump,sha,read,argparse,INDEX,entry,TILES
from bridge_clock_grid import WIDTH,STEP,HERTZ,PAIRS,SINGLES
from bridge_polar import frequency_axes
from bridge_deck import projection
from datetime import datetime

RULE=Path(__file__).with_name('bridge_tandem_plan.json')
FROZEN=read(RULE)


def timing(d):
    f=d/'bridge_clock_grid.json'
    assert sha(f.read_bytes())==FROZEN['clock_json']
    return read(f)['clocks']


def geometry(s,c):
    info=c['metadata']
    kr,ka,r=frequency_axes(info,(TILES[s[:6]][1],info['NumCols']))
    t=np.linspace(0,info['Timeline/CollectDuration'],100001)
    poly=info['pfa']
    a=np.polynomial.polynomial.polyval(t,poly)
    if a[0]>a[-1]:a,t=a[::-1],t[::-1]
    assert np.all(np.diff(a)>0)
    return dict(kr=kr,ka=ka,valid=r,angle=a,t=t,info=info)


def mask(g,center,width=WIDTH):
    # unlike Umbra-04, two pairs have increasing azimuth frequency with time.
    z=g['info']
    kr,ka,r=g['kr'],g['ka'],g['valid']
    edges=np.polynomial.polynomial.polyval(center+np.array([-.5,.5])*width,z['pfa'])
    low,high=np.sort(np.tan(edges))
    bounds=kr[r,None]*[low,high]
    assert bounds.min()>z['PFA/Kaz1'] and bounds.max()<z['PFA/Kaz2']
    start=int(np.ceil(bounds.min()/ka[1]))
    end=int(np.floor(bounds.max()/ka[1]))+1
    idx=np.arange(start,end)
    y=ka[idx][None,:]
    keep=r[:,None]&(y>=kr[:,None]*low)&(y<=kr[:,None]*high)
    return idx,keep


def point_response(g,center,offset,date_delta,width=WIDTH,hz=HERTZ):
    idx,keep=mask(g,center,width)
    r,c=np.where(keep)
    y=g['ka'][idx[c]]
    k=g['kr'][r]
    phase=np.arctan2(y,k)
    tx=np.interp(phase,g['angle'],g['t'])
    assert np.max(abs(tx-center))<=width/2+1.e-8
    w=2*np.pi*hz
    signal=np.sin(w*(tx+date_delta))/w*.001
    moving=np.mean(np.exp(-2j*np.pi*k*signal))
    stationary=np.mean(np.exp(-2j*np.pi*(y*offset[1]+k*offset[0])))
    return moving,stationary,float(tx.mean()),float(y.mean()),len(r)


def samples(u,t,k):
    a=np.angle(u[...,1:]*np.conj(u[...,:-1]))
    return -1000*a/(2*np.pi*k*np.diff(t))


def corr(a,b):
    x=a-np.mean(a,axis=-1,keepdims=True)
    y=b-np.mean(b,axis=-1,keepdims=True)
    norm=np.sqrt(np.sum(x*x,axis=-1)*np.sum(y*y,axis=-1))
    return np.divide(np.sum(x*y,axis=-1),norm,out=np.zeros_like(norm),where=norm>1.e-20)


def run(d):
    clocks=timing(d)
    results={}
    for code in PAIRS:
        first,second=[code+member for member in ['U07','U08']]
        c=[entry(d,s)[1] for s in [first,second]]
        p=[projection(v) for v in c]
        geo=[geometry(first,c[0]),geometry(second,c[1])]
        z=geo[0]['info']
        t=np.array(clocks[code]['reference'])
        slope=np.polyfit(t,z['Grid/Row/KCtr']*np.tan(np.polynomial.polynomial.polyval(t,z['pfa'])),1)[0]
        distance=HERTZ/abs(slope)
        basis=[np.array(w['matrix'])[:,:2]*[[v['metadata']['Grid/Row/SS']],[v['metadata']['Grid/Col/SS']]] for w,v in zip(p,c)]
        xy=np.linalg.solve(basis[0],[0.,distance])
        phase=np.arange(16)*2*np.pi/16
        v={}
        meta={}
        for i,mode in [(0,'reference'),(1,'utc'),(1,'view')]:
            centers=np.array(clocks[code][mode])
            offset=basis[i]@xy
            epoch=i*clocks[code]['epoch_s']
            k=c[i]['metadata']['Grid/Row/KCtr']
            responses=[point_response(geo[i],x,offset,epoch) for x in centers]
            motion,fixed,mid,ky,count=map(np.array,zip(*responses))
            simulated=1.+.6*np.exp(1j*phase[:,None])*fixed
            primary=samples(motion,centers,k)
            stationary=samples(simulated,centers,k)
            v[mode]=[primary,stationary]
            truth=np.cos(2*np.pi*HERTZ*(epoch+(centers[:-1]+centers[1:])/2))
            meta[mode]=dict(offset_m=offset,velocity_rms=primary.std(),correlation=corr(primary,truth),
                         center_shift_s=mid-centers,ka=ky,samples=count,static_phase_rms=stationary.std(axis=-1))
        scores={}
        for i,key in enumerate(['motion','static']):
            utc=corr(v['reference'][i],v['utc'][i])
            view=corr(v['reference'][i],v['view'][i])
            margin=float(np.median((utc-view)*[1.,-1.][i]))
            scores[key]=dict(utc=utc,view=view,margin=margin,passes=margin>.10)
            print(code,key,'utc',round(float(np.median(utc)),4),'angle',round(float(np.median(view)),4),'margin',round(margin,4),flush=True)
        results[code]=dict(distance_m=distance,horizontal_m=xy,settings=meta,scores=scores,
                 passes=all(k['passes'] for k in scores.values()))
    dump(d/'bridge_tandem_response.json',dict(protocol=sha(RULE.read_bytes()),geometry=results,
       passes=all(results[key]['passes'] for key in PAIRS[1:]),note='Known response of a single moving target or two stationary ones. No actual bridge velocity observed.'))
    print(sha((d/'bridge_tandem_response.json').read_bytes()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    q=p.parse_args()
    run(q.folder)

