"""Reconstruct the Campbell controls, including ordered comparisons and the phase-shuffled spectrum.
https://www.accadradinuovo.com/Lab/giza_sar/pozzo_12dic/pozzo_12dic.zip
"""
from campbell import (x,focus,guide,np,precision,STEP,OFFSETS,digest,layout,summary,write,
                      json,Path,argparse,zipfile)

FIELDS={'mass':'somma_centrale','west':'ovest','east':'est','peak':'picco','historic_mass':'somma_banda_storica',
        'largest_other':'massimo_altre_bande'}


def compare(row,target):
    err=max(abs(row[k]-target[v]) for k,v in FIELDS.items())
    mismatch=(row['passes']!=bool(target['esito']) or row['point']!=target['posizione'] or row['depth_m']!=target['z_m'])
    return dict(class_or_location_changed=bool(mismatch),max_difference=float(err))


def phases(sc,pts):
    # preserve the exact strip extents, array order and seed of the random-phase control. The mean brightness is not a spatial ground truth.
    pts=pts[:,::-1]
    prf=float(sc.properties['iceye:processing_prf'])
    first=np.array([-1275.5,-1273.5])
    lo,hi=pts[:,1].min()-64,pts[:,1].max()+64
    image=x.read_strip(sc,lo,hi)
    image,test=x.noise(image)
    spectrum,err=x.spectrum(image,prf,first[0],first[1]+2549)
    test.update(dft=err)
    return dict(pts=pts,lo=lo,first=first,prf=prf),[spectrum[:-2],spectrum[2:]],test


def read_maps(y,scale,dt):
    maps,checks=focus.focus(y,scale,dt,w=1300,z=guide.DEPTH,ratios=(.3,),positions=(5,10),check=True)
    return dict(p5=summary(maps['b0.3_p5']),p10=summary(maps['b0.3_p10']),test_max=max(checks))


def study(a):
    x.check(a.archive,guide.PACKAGE)
    sc=x.scene(a.iceye)
    try:
        with zipfile.ZipFile(a.archive) as f:
            pts,scales,log=layout(sc,f)
            src,banks,test=phases(sc,pts[0])
            dt=16.193/(.746*sc.properties['iceye:processing_prf'])
            results={}
            for kind,step in STEP.items():
                member=next(n for n in f.namelist() if n.startswith('campbell/esiti_'+kind+'_') and n.endswith('controlli.json'))
                ref=json.loads(f.read(member))['controlli']
                records={}
                for d in OFFSETS:
                    base=a.work/f'line_{d}_{kind}'
                    q=json.loads(base.with_suffix('.json').read_bytes())
                    x.check(base.with_suffix('.npz'),q['trace_sha256'])
                    with np.load(base.with_suffix('.npz'),allow_pickle=False) as saved:
                        assert np.array_equal(saved['rc'],pts[d])
                        y=focus.correct(dict(raw=saved['raw'],spacing=sc.spacing[::-1]))
                    if d==0:original=y
                    tag='parallela_'+str(d) if d else 'central'
                    trial=read_maps(y,scales[d],dt)
                    for v in ['p5','p10']:
                        assert trial[v]['passes']==q['b0.3_'+v]['passes']
                    records[tag]=trial
                new=a.work/f'scramble_{kind}.npz'
                if not new.exists():
                    tr,meta=precision.trace(src,banks,2.,850,context_step=step)
                    assert meta['context_disagreements']==meta['grid_disagreements']==0
                    np.savez_compressed(new,raw=tr,metadata=json.dumps(meta),rc=pts[0])
                    with new.with_suffix('.sha256').open('x') as out:out.write(digest(new.read_bytes())+'  '+new.name+'\n')
                fingerprint=new.with_suffix('.sha256').read_text().split()[0]
                x.check(new,fingerprint)
                with np.load(new,allow_pickle=False) as saved:
                    assert np.array_equal(saved['rc'],pts[0])
                    t=focus.correct(dict(raw=saved['raw'],spacing=sc.spacing[::-1]))
                records['rumore']=read_maps(t,scales[0],dt)
                for seed in range(1901,1911):
                    p=np.random.default_rng(seed).permutation(original.shape[1])
                    records[f'permutazione_{seed}']=read_maps(original[:,p],scales[0],dt)
                assert len(ref)==17 and set(ref)==set(records)-{'central'}
                for tag,r in ref.items():records[tag].update(check=compare(records[tag]['p10'],r))
                entry=dict(archive=member,control_digest=fingerprint,records=records,
                     resolved={p:[n for n,v in records.items() if v[p]['passes']] for p in ['p5','p10']},
                     delta=max(v['check']['max_difference'] for v in records.values() if 'check' in v),
                     different=[k for k,v in records.items() if 'check' in v and v['check']['class_or_location_changed']])
                results[kind]=entry
                print(kind,entry['resolved'],entry['different'],entry['delta'],flush=True)
                write(a.work/'field_controls.json',dict(spectrum=test,source=guide.DIRECT,checksum=guide.PACKAGE,
                      coordinates=log['layout_recovered'],banks=results,complete=len(results)==2))
    finally:sc.f.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('work','archive','iceye'):p.add_argument('--'+key,type=Path,required=True)
    study(p.parse_args())

