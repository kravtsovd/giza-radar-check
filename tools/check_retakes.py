"""Audit the remapped G 6034 entrances without looking for a better rule.

Protocol https://github.com/kravtsovd/giza-radar-check/issues/2#issuecomment-7663847012
Input: three passes on two registration grids, each measured for three marks
and north and south controls. Reuse the released 80 rows for the original scores.
Pass --data <folder> and --package <public data> when checking a new edition.
"""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
from scipy.stats import spearmanr

DATA=Path(__file__).resolve().parents[1]/'data'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def expect(test,where):
    if not test:raise ValueError(str(where))
def get(p):
    return json.loads(p.read_bytes())

def estimate(scores):
    # independently normalize three curves, then take the lower middle index in any tie.
    expect(scores.shape==(3,3,200) and np.isfinite(scores).all(),'profile shape')
    m=scores.max(axis=-1,keepdims=True)
    f=np.partition(np.divide(scores,m,out=np.zeros_like(scores),where=m>0),1,axis=0)[1]
    out=[]
    for v in f:
        expect(v.max()>0,'empty peak')
        ties=np.flatnonzero(v==v.max())
        out.append(float(ties[(len(ties)-1)//2]+1)*.25)
    return np.array(out)

def recalc(data,package):
    folder=package/'evidence/validation'
    raw=data/'retakes.json'
    expect(digest(raw)=='1b63b8b02c1f96423f57b80a38df6fc1ae62e62d4e8a1b1efe649f4044c0a087','retake score digest')
    rect=get(raw)
    ref=package/'signed/validation'
    sites=sorted(get(folder/'targets.json')['targets'],key=lambda x:x['id'])
    truth=get(folder/'key.json')
    geo=truth['horizontal_registration']
    affine=geo['registrations']['W2']['affine_rows_x_y_constant_to_east_north_m']
    rows=rect['marks']
    ids=[x['id'] for x in sites]
    idx=[ids.index(row['id']) for row in rows]
    answers=truth['answers']
    expected={'G 6034 H':[930,332],'G 6034 K':[930,375],'G 6034 L':[930,391]}
    names=[m['object'] for m in rows]
    expect(len(ids)==80 and set(names)==set(expected) and len(rows)==3,'marks')
    for r in rows:
        a=answers[r['id']]
        expect(a['object']==r['object'] and a['plan_mouth_pixel']==r['old_pixel'] and a['mouth_wgs84']==r['original'],r['object'])
        x,y=expected[r['object']]
        ll=(x*np.array(affine[0])+y*np.array(affine[1])+affine[2])/np.array(geo['east_north_metres_per_degree'])+geo['local_origin_lon_lat_deg']
        expect(r['new_pixel']==[x,y] and np.array_equal(ll.round(7),[r['repaired']['lon'],r['repaired']['lat']]),'coordinates')
    k,l=names.index('G 6034 K'),names.index('G 6034 L')
    expect(rows[l]['repaired']==rows[k]['original'],'overlap')
    depths=np.asarray([float(answers[i]['depth_m']) for i in ids])
    groups=np.asarray([s['building_group'] for s in sites])
    other=np.array([np.median(depths[groups!=g]) for g in groups])
    def report(v):
        err=np.abs(v-depths)
        return dict(hits=int((err<=3).sum()),mae_m=float(err.mean()),rank=float(spearmanr(v,depths)[0]))
    result=dict(truth=depths[idx].tolist(),benchmark=report(other),methods={})
    filenames=['20240916','20241004','20250602']
    for method,seal in zip(['original','finer'],get(ref/'seals.json'),strict=True):
        orig=ref/method/'forecast.json'
        expect(digest(orig)==seal['forecast'],'signed input')
        doc=get(orig)
        current=rect['variants'][method]
        obs=current['passes']
        out=result['methods'][method]={}
        expect(sorted(obs)==filenames,'dates')
        transfers=[]
        for tag in ('center','north','south'):
            old=doc['records'][tag]
            expect([r['id'] for r in old]==ids,'order')
            x=np.array([r['predicted_m']['open'] for r in old],dtype=float)
            previous=[]
            new=[]
            for d in filenames:
                p=folder/method/(d+'_profiles.npz')
                expect(digest(p)==p.with_suffix('.sha256').read_text().split()[0],p.name)
                row=obs[d]
                expect(row['measurements']==315 and row['grid_disagreements']==0,'grid')
                with np.load(p,allow_pickle=False) as a:
                    previous.append(a[tag+'_open'][idx].copy())
                new.append(np.array(row['scores'][tag]))
                transfers.append(float(abs(previous[-1][k]-new[-1][l]).max()))
            before=estimate(np.stack(previous))
            after=estimate(np.stack(new))
            expect(np.array_equal(before,x[idx]) and after[l]==before[k],'prior and overlap')
            for i,r in enumerate(rows):
                val=current['results'][tag][r['object']]
                expect(val==dict(id=r['id'],before=before[i],after=after[i]),[tag,i])
            adjusted=x.copy()
            adjusted[idx]=after
            out[tag]=dict(old=before.tolist(),repeat=after.tolist(),signed=report(x),sensitivity=report(adjusted))
        out['max_repeated_curve_difference']=max(transfers)
        out['comparison_scores']=len(transfers)*200
    return result

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path,default=DATA)
    cli.add_argument('--package',type=Path,default=DATA)
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    result=recalc(args.data,args.package)
    p=args.data/'retake_audit.json'
    if args.write:
        with p.open('x') as f:json.dump(result,f,allow_nan=False,indent=2);f.write('\n')
    saved=get(p)
    expect(result['truth']==saved['truth'],'depths')
    for k,v in result['benchmark'].items():expect(abs(v-saved['benchmark'][k])<1.e-12,k)
    for method,entry in result['methods'].items():
        print(method,entry['center'],entry['max_repeated_curve_difference'])
        for which in ['center','north','south']:
            for k in ('old','repeat'):expect(saved['methods'][method][which][k]==entry[which][k],k)
            for kind in ['signed','sensitivity']:
                for k,v in entry[which][kind].items():
                    expect(abs(saved['methods'][method][which][kind][k]-v)<1.e-12,(method,which,kind,k))
        for key in ('max_repeated_curve_difference','comparison_scores'):
            expect(saved['methods'][method][key]==entry[key],key)
    print('All 18 estimates checked.',digest(p))

