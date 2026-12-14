"""Sensitivity to a local translation before and after the two-step tracker.
Protocol https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7683501681 .
Run after independent_score.py with the same cache and work directories.
"""
from pathlib import Path
import argparse,json,time
import numpy as np
from scipy import fft
import independent_score as sc
from independent_score import bp,track,geo,loc

SOURCE='https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7683501681'
MM=np.array([0.,.5,1,3,10,30,100,300])
LABELS=[f'{m:g} mm' for m in MM]+['0.3 RMS','3 RMS']
INDICES=np.arange(4)*5
T=loc.TARGET
C=loc.SITE_COUNT
FILES=track.SOURCES+('independent_score.py','independent_sensitivity.py')
assert len(LABELS)==10 and C==15


def measured(work,cache,day,first):
    stem=track.make_stem(day,first,'image')
    a=json.loads((work/(stem+'_score.json')).read_bytes())
    tr=work/(stem+'_tracks.npz')
    assert bp.sha(tr.read_bytes())==a['data'] and a['score_code']==bp.signature(FILES[:-1])
    g=bp.theory.fields(cache,day,first)
    d=loc.positions(g)
    with np.load(tr,allow_pickle=False) as f:
        np.testing.assert_array_equal(d['index'],f['index'])
        np.testing.assert_array_equal(d['unique'],f['pixels'])
        recorded=f['values']
        y,_=sc.unpack(d,recorded)
    u=y[INDICES,T]
    rms=np.sqrt(np.mean(np.sum(u*u,axis=-1),axis=-1))
    amplitudes=np.column_stack([np.tile(MM/1.e3,(len(u),1)),.3*rms,3*rms])
    additions=[]
    for j,i in enumerate(INDICES):
        r=d['rows'][i]
        assert r['group']=='port' and r['shift']==0 and r['id']==a['records'][j]['id']
        additions.append(geo.span(d['rate'][i,T],r['height']-r['target_m']))
    delta=amplitudes[:,:,None,None]*np.array(additions)[:,None]
    return stem,d,a,recorded,y,amplitudes,delta


def retrack(work,stem,d,recorded,delta):
    out=work/(stem+'_sensitivity.npz')
    code=bp.signature(FILES)
    if out.exists():
        with np.load(out,allow_pickle=False) as f:
            assert str(f['code'])==code
            np.testing.assert_array_equal(delta,f['applied'])
            return f['recovered']
    ids=d['index'].reshape(-1)[:len(d['rows'])*C].reshape(-1,C)[INDICES]
    truth=recorded[:,ids,:2].transpose(1,2,0,3)
    step=np.array(d['meta']['spacing_range_az_m'])
    b=d['b']
    h=b['sep']//2
    assert b['step']==1 and delta.shape==(4,10,b['K'],2)
    path=work/(stem+'.npz')
    assert bp.sha(path.read_bytes())==json.loads(path.with_suffix('.json').read_bytes())['npz']
    with np.load(path,allow_pickle=False) as f:
        views=track.Views(f['image'],d)
    change=np.zeros((4,10,C,b['K'],2))
    partial=work/(stem+'_sensitivity_part.npz')
    start=0
    if partial.exists():
        with np.load(partial,allow_pickle=False) as f:
            assert str(f['code'])==code
            np.testing.assert_array_equal(f['applied'],delta)
            start=int(f['start'])
            change[:]=f['recovered']
    tick=time.monotonic()
    for k in range(start,b['K']):
        mid=b['first_center']+k
        for j,pix in enumerate(ids):
            a=views.patch(mid-h,pix).astype(complex)
            v=views.patch(mid+h,pix).astype(complex)
            base=fft.fft2(v,workers=1)
            for r,shift in enumerate(delta[j,:,k]):
                # (range, azimuth) in meters maps to negative (row, col) for motion of the second chip.
                ds=np.broadcast_to(-(shift/step)[::-1],(C,2))
                moved=track.displace(base,ds) if r else v
                t=track.register(a,moved)[:,:2].astype(np.float32)
                if not r:np.testing.assert_array_equal(t,truth[j,:,k])
                change[j,r,:,k]=(t.astype(float)-truth[j,:,k])*step
        if k%25==0 or k+1==b['K']:
            print(stem,k+1,b['K'],round(time.monotonic()-tick,2),flush=True)
            bp.save(partial,start=k+1,code=code,applied=delta,recovered=change)
    bp.save(out,code=code,applied=delta,recovered=change)
    return change


def assess(work,cache,day,first):
    stem,d,a,recorded,y,amplitudes,delta=measured(work,cache,day,first)
    change=retrack(work,stem,d,recorded,delta)
    assert not change[:,0].any()
    limit=a['angular_limit_m']
    rows=[]
    for j,i in enumerate(INDICES):
        info=d['rows'][i]
        reference=a['records'][j]['cases']['default']
        for r,name in enumerate(LABELS):
            target=delta[j,r]
            found=change[j,r]
            def stats(v):
                err=v-target
                rms=lambda w:np.sqrt(np.mean(np.sum(w*w,axis=-1)))
                norm=amplitudes[j,r]
                return dict(unchanged=float(np.mean((v==0).all(axis=-1))),
                       rms_mm=float(1000*rms(v)),error_mm=float(1000*rms(err)),
                       gain=float(np.mean(np.sum(v*target,axis=-1))/(norm*norm)) if r else None,
                       relative_error=float(rms(err)/norm) if r else None)
            res=dict(id=info['id'],level=name,radius_mm=float(amplitudes[j,r]*1000),
                     center=stats(found[T]),all_columns=stats(found))
            for path,v in [('late',target[None]),('early',found)]:
                q=sc.response(y[i]+v,d['rate'][i],int(i),info,limit,info['target_m'],d['b']['W'])['port_gate']
                h=int((np.array(reference['shifted'])>=q['score']).sum())
                res[path]=dict(score=q['score'],height=q['global_height_m'],depth_rivals=q['depth_rivals'],
                               spatial_rivals=h,passed=h==0 and q['depth_rivals']<=1)
                if not r:
                    assert abs(q['score']-reference['score'])<1e-10
                    assert res[path]['passed']==reference['passed']
            rows.append(res)
    v=dict(block=stem,code=bp.signature(FILES),protocol=SOURCE,checked=4*C*d['b']['K'],
           stored_scores=bp.sha((work/(stem+'_score.json')).read_bytes()),cases=rows)
    bp.write(work/(stem+'_sensitivity.json'),v)
    return v


def combine(records):
    assert len(records)==4 and len(set(a['code'] for a in records))==1
    out=dict(protocol=SOURCE,blocks=[v['block'] for v in records],zero_checks=sum(v['checked'] for v in records),summary=[])
    for level in LABELS:
        cases=[[c for c in a['cases'] if c['level']==level] for a in records]
        allcases=sum(cases,[])
        row=dict(level=level,radius_minmax_mm=[float(k([c['radius_mm'] for c in allcases])) for k in (min,max)])
        for p in ('center','all_columns'):
            row[p]={k:np.quantile([c[p][k] for c in allcases],[0,.5,1]).tolist()
                    for k in allcases[0][p] if allcases[0][p][k] is not None}
        for path in ('early','late'):
            win=[[c['id'] for c in group if c[path]['passed']] for group in cases]
            same=sorted(set.intersection(*[set(w) for w in win]))
            row[path]=dict(winners=win,same=same,total=sum(map(len,win)),passes=len(same)>=3)
        out['summary'].append(row)
        print(level,row['early']['total'],row['late']['total'],len(row['early']['same']),len(row['late']['same']))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--cache',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    rec=[]
    for start in bp.CFG['initial']:
        for day in geo.DAY:
            if args.cache:rec.append(assess(args.work,args.cache,day,start))
            else:rec.append(json.loads((args.work/(track.make_stem(day,start,'image')+'_sensitivity.json')).read_bytes()))
    bp.write(args.out,combine(rec))

