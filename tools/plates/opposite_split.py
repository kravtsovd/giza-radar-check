"""Orthogonal split of the geographical contrast in opposite.py.
analysis. Comparing columns after averaging over depths
can succeed even if the same nominal depths do not agree at a position.
See opposite_plan.json for the links, axes and distinction between P7 and P8.
"""
from opposite import *
from scipy.ndimage import uniform_filter1d


def compact(x):
    return dict(cosine=x['cosine'],other_ge=x['others_ge'],shift=x['shift'],best=x['best'])


def components(x,y):
    # First remove brightness at each nominal depth. Then split into the column mean
    # repeated down the column and the remaining position-depth interaction.
    u,v=[m-m.mean(axis=1,keepdims=True) for m in (x,y)]
    s,t=u.mean(axis=0),v.mean(axis=0)
    a,b=u-s,v-t
    den=(np.sum(u*u)*np.sum(v*v))**.5
    n=len(u)
    raw=score(u,v,True)
    horizontal=score(s,t,True)
    focus=score(a,b,True)
    whole=np.array([np.sum(u*np.roll(v,j,axis=1))/den for j in range(N)])
    profiles=n*np.array([np.sum(s*np.roll(t,j)) for j in range(N)])/den
    cells=np.array([np.sum(a*np.roll(b,j,axis=1))/den for j in range(N)])
    assert np.max(abs(whole-profiles-cells))<2.e-12
    assert np.max(abs(whole-raw['scores']))<6.e-8
    assert np.max(abs(profiles/profiles.max()*horizontal['best']-horizontal['scores']))<1.5e-7
    z=np.array([dot(a,np.roll(b,j,axis=0)) for j in range(n)])
    assert abs(sum(z))<2.e-12
    assert np.max(abs(cells/cells.max()*focus['best']-focus['scores']))<1.5e-7
    def nbest(sig,r=3):
        # Pick separate high columns without moving to the other curve's maxima.
        vals=sorted(range(len(sig)),key=lambda j:-sig[j])
        pos=[]
        for j in vals:
            if all(abs(k-j)>=12 for k in pos):pos.append(j)
            if len(pos)==r:break
        return pos
    peak1,peak2=nbest(s,6),nbest(t,6)
    indiv=s*t
    pos=int(np.argmax(indiv))
    tail=[]
    for length in [5,10,20,25,40]:
        jc=[]
        for j in range(N-length+1):
            ok=(np.arange(N)<j)|(np.arange(N)>=j+length)
            jc.append(float(np.corrcoef(s[ok],t[ok])[0,1]))
        tail.append(dict(removed=length,minimum=min(jc),start=int(np.argmin(jc)),maximum=max(jc)))
    smooth=[]
    for size in (3,7,15,21,25,35,51):
        # Truncate through reflection to avoid connecting opposite corners.
        ls,lt=(uniform_filter1d(w,size,mode='reflect') for w in (s,t))
        smooth.append(dict(size=size,smooth=compact(score(ls,lt)),detail=compact(score(s-ls,t-lt))))
    crop=[]
    for d in [0,10,20,30,40]:
        xx=s[d:len(s)-d]; yy=t[d:len(t)-d]
        cand=[]
        for j in range(-60,61):
            v1=xx[max(0,j):min(len(xx),len(xx)+j)]
            v2=yy[max(0,-j):min(len(xx),len(xx)-j)]
            cand.append(float(np.corrcoef(v1,v2)[0,1]))
        crop.append(dict(trim=d,at_zero=cand[60],best=max(cand),best_shift=int(np.argmax(cand))-60,
            alternative_ge=sum(w>=cand[60]-1.e-12 for w in cand)-1))
    return dict(combined=compact(raw),lateral=compact(horizontal),interaction=compact(focus),
                lateral_contribution=float(profiles[0]),interaction_contribution=float(cells[0]),
                depth_offsets=dict(alternatives=n-1,ge=int(np.sum(z[1:]>=z[0]-1.e-12)),best=float(z.max()),
                    best_shift_m=float((int(np.argmax(z))+n//2)%n-n//2)*.25),
                east_top_six=peak1,west_from_south_top_six=peak2,
                max_product_at=pos,without_contiguous_range=tail,smoothed=smooth,no_wrap=crop,
                east_profile=np.round(s,7).tolist(),west_from_south_profile=np.round(t,7).tolist())


def report(folder,items):
    pics=[sample(load(folder,s),s) for s in items]
    runs={}
    for f in (6,12,18,24):
        a,b=[values(s,p,f) for s,p in zip(items,pics)]
        for lo,hi in (BANDS if f==12 else [BANDS[0]]):
            region=(Z>=lo)&(Z<hi)
            r=components(a[region],b[region,::-1])
            runs[f'{f}_{lo}_{hi}']=r
            if f==12 and lo==5:
                print('main',r['combined'],r['lateral'],r['interaction'],r['lateral_contribution'],r['interaction_contribution'])
                print('peaks',r['east_top_six'],r['west_from_south_top_six'],r['depth_offsets'])
                print('cuts',[(x['removed'],round(x['minimum'],3),x['start']) for x in r['without_contiguous_range']])
                print('detail',[(x['size'],x['detail']['cosine']) for x in r['smoothed']])
    return runs


def main():
    p=argparse.ArgumentParser()
    p.add_argument('photos',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--frames',type=Path)
    a=p.parse_args()
    out=dict(plan=hashlib.sha256(PLAN.read_bytes()).hexdigest(),source='See opposite_plan.json and opposite.py',
        note='Exploratory. Interaction removes both row and column means. Stripes are shared across depths. Arbitrary origin in the graph of shifted solutions.',
        photos=report(a.photos,SOURCES[:2]))
    if a.frames:out['video']=report(a.frames,SOURCES[2:])
    a.out.write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')


if __name__=='__main__':
    main()

