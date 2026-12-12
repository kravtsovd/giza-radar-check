"""Bound contradictions to a monotone color channel on the registered slides. See green_plan.json."""
from display import HERE, PLAN, sha, np, json, unpack, HVO, crop, load, maps, Path, ArgumentParser, cKDTree
from scipy.ndimage import minimum_filter, maximum_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from itertools import product
import math

BASE=HERE/'display_results.json'
PL=HERE/'green_plan.json'
REFERENCE=json.loads(BASE.read_bytes())['sites']
def box(a,x,y,d):
    # floor and ceil include all four bilinear vertices at either displacement endpoint.
    xx,yy=np.floor(x).astype(int),np.floor(y).astype(int)
    X,Y=np.ceil(x).astype(int),np.ceil(y).astype(int)
    assert (xx>=d).all() and (yy>=d).all() and (X+d<a.shape[1]).all() and (Y+d<a.shape[0]).all()
    vv=np.array([[im[j,i] for j,i in product([yy,Y],[xx,X])] for im in
                 (minimum_filter(a,2*d+1),maximum_filter(a,2*d+1))])
    return np.column_stack((vv[0].min(0),vv[1].max(0)))
def test(x,y,eps,valid):
    ids=np.flatnonzero(valid)
    a,b=x[ids],y[ids]
    dx=a[:,0][None,:]-a[:,1][:,None]-2*eps
    dy=b[:,0][:,None]-b[:,1][None,:]-2*eps
    bad=(dx>0)&(dy>0)
    if not bad.any():return dict(count=len(ids),contradictions=0,disjoint=0,must_change=0)
    # strict disjoint order in both coordinates is transitive. A maximum matching gives chains, any feasible set contains at most one member per chain.
    mate=maximum_bipartite_matching(csr_matrix(bad),perm_type='column')
    paired=np.flatnonzero(mate>=0)
    assert bad[paired,mate[paired]].all() and len(set(mate[paired]))==len(paired)
    used=set()
    for i in paired:
        if i not in used and mate[i] not in used:used.update((int(i),int(mate[i])))
    margins=np.minimum(dx,dy)
    i,j=np.unravel_index(np.argmax(margins),bad.shape)
    return dict(count=len(ids),contradictions=int(bad.sum()),must_change=len(paired),disjoint=len(used)//2,
                strict_gap=float(margins[i,j]),witness=ids[[i,j]])
def bounds(site,images):
    p=PLAN[site]
    v,q=maps(images,site)
    ny,nx=v['raw'].shape[:2]
    xx,yy=np.meshgrid(np.arange(math.ceil(.04*(nx-1)),.96*(nx-1),12),
                      np.arange(math.ceil(.52*(ny-1)),.96*(ny-1),12))
    x,y=xx.ravel(),yy.ravel()
    green={d:{k:box(v['raw'][:,:,i],x,y,d)for i,k in enumerate('RGB')}for d in [1,3,5]}
    out={}
    for i,h in enumerate(HVO):
        rect=p['channel'][i]
        info=REFERENCE[site]['links']['rgb_'+h]
        assert info['passes']
        a,b,c,e=info['affine']
        field=v[h][0]
        u=((x/(nx-1)-.5)*a+.5+c)*(field.shape[1]-1)
        w=((y/(ny-1)-.5)*b+.5+e)*(field.shape[0]-1)
        bar=p['bars'][i]
        im=images[p['hvo']]
        ref=np.median(crop(im,bar[:4]),axis=1)[2:-2]
        gaps=cKDTree(ref).query(crop(im,rect))[0]
        lower,upper=q[h]['display_range']
        channels={h+k:[] for k in 'RGB'}
        for d in [1,3,5]:
            bins=box(field,u,w,d)
            distances=box(gaps,u,w,d)
            keep=(distances[:,1]<=50)&(bins[:,0]>lower+.005)&(bins[:,1]<upper-.005)
            use=np.ones(x.shape,bool)
            for eps in [.01,.025,.05]:
                assert test(bins,bins,eps,use)['contradictions']==0
                for k,rgb in green[d].items():
                    row={'d':d,'eps':eps}
                    for key,valid in [('all',use),('near_ramp',keep)]:
                        for dec in [False,True]:
                            step=test(bins,-rgb[:,::-1] if dec else rgb,eps,valid)
                            witness=step.pop('witness',None)
                            if d==3 and eps==.025 and witness is not None:
                                step['locations']=[dict(input_xy=[rect[0]+u[j],rect[1]+w[j]],input_interval=bins[j],
                                                       output_xy=[p['composite'][0]+x[j],p['composite'][1]+y[j]],
                                                       output_interval=rgb[j],max_rgb_distance=distances[j,1])for j in witness]
                            row[key+('_decreasing' if dec else '')]=step
                    channels[h+k].append(row)
        out.update(channels)
    return out
def run(args):
    x=np.repeat(np.array([[0.],[.2],[.4],[.6],[.8]]),2,1)
    base=test(x,x[::-1],.025,np.ones(5,bool))
    assert (base['contradictions'],base['must_change'],base['disjoint'])==(10,4,2)
    im=load(args)
    result={'program':sha(Path(__file__)),'plan':sha(PL),'previous':sha(BASE),'decoder':sha(HERE/'display.py'),
            'intervals':'The printed intervals span the pixel neighborhoods before adding eps to each endpoint. strict_gap includes both allowances.',
            'interpretation':'A contradiction is one robust inversion. disjoint counts a set of separated pairs. must_change uses all chain links. Both bound how many sample intervals need changing. Neither is a probability.',
            'sites':{site:bounds(site,im) for site in ['Khafre','Menkaure']}}
    args.out.write_text(json.dumps(result,indent=1,allow_nan=False,default=unpack)+'\n')
    print(sha(args.out))
    for site,r in result['sites'].items():print(site,[(k,r['OG'][4][k]['must_change'],r['OG'][4][k]['count'])for k in ['all','near_ramp']])
if __name__=='__main__':
    ap=ArgumentParser()
    for k in [*PLAN['sources'],'out']:ap.add_argument('--'+k,type=Path,required=True)
    run(ap.parse_args())

