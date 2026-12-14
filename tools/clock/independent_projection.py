"""Compare two projections to a whole-block match, without reading the radar signal.
See independent_plan.json for raw metadata, version hashes and units.
"""
# a projection mismatch changes the centers from which the same orbit model extracts shifts.
from pathlib import Path
import argparse
import numpy as np
import independent_image as bp
import independent_locations as loc


def estimate(p,g,gr,initial):
    # Equal weight for all pulses, no phase wraps. Residuals compare total transmit plus receive distance.
    uv=np.stack([g['az'],gr['u']])
    step=np.array([g['da']/4,g['dr']])
    mid=np.array([gr['rows']//2,gr['cols']//2])
    base=np.array([gr['cy'],gr['cx']])
    sensors=[g['p'],g['q']]
    def length(point):
        return sum(np.linalg.norm(point-s,axis=1) for s in sensors)
    true=length(p)
    q=step*(initial-mid)+base
    error0=length(np.einsum('i,ij->j',q,uv))-true
    for _ in range(3):
        r1,r2=[np.einsum('i,ij->j',q,uv)-s for s in sensors]
        t1,t2=[np.linalg.norm(r,axis=1) for r in [r1,r2]]
        jac=np.einsum('ni,ji->nj',r1/t1[:,None]+r2/t2[:,None],uv)
        delta=np.linalg.solve(np.einsum('ni,nj->ij',jac,jac),np.einsum('ni,n->i',jac,true-t1-t2))
        q+=delta
    assert np.max(abs(delta))<1.e-6
    error1=length(np.einsum('i,ij->j',q,uv))-true
    def summarize(x):
        return [float(np.sqrt(np.mean(x*x))),float(np.max(abs(x))),float(abs(np.exp((2j*np.pi*g['fc']/bp.theory.C)*x).mean())**2)]
    return (q-base)/step+mid,summarize(error0),summarize(error1)


def one(day,start,cache):
    g=bp.theory.fields(cache,day,start)
    d=loc.positions(g)
    s=d['s']
    gr=bp.grid(g,s)
    dx=np.array([g['da']/4,g['dr']])
    ij=[i for i,r in enumerate(d['rows']) if r['group']!='survey' and not r['shift']]
    pos=d['position'][ij,loc.TARGET]
    mid=loc.physical_rc(pos,g,gr)
    ids=[d['rows'][i]['surface_index'] for i in ij]
    orig=bp.rc(g,s,gr,s['en'][ids],s['top'][ids])
    out=[]
    for i,p in enumerate(pos):
        z,old,new=estimate(p,g,gr,mid[i])
        row=d['rows'][ij[i]]
        out.append(dict(group=row['group'],name=row['id'],en_m=row['en'],top_m=row['height'],
                      port_rc=orig[i].tolist(),mid_rc=mid[i].tolist(),whole_rc=z.tolist(),
                      mid_minus_port_px=(mid[i]-orig[i]).tolist(),
                      mid_minus_port_m=((mid[i]-orig[i])*dx).tolist(),
                      whole_minus_mid_m=((z-mid[i])*dx).tolist(),mid_metrics=old,whole_metrics=new))
    return dict(day=day,start=start,spacing=dx.tolist(),count=g['count'],pulse_sha=g['hash'],centers=out,
              max_whole_mid_px=np.max(abs(np.array([(r['whole_minus_mid_m']) for r in out])/dx),axis=0).tolist(),
              min_whole_coherence=min(r['whole_metrics'][2] for r in out))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    rows=[one(day,start,a.cache) for start in bp.CFG['initial'] for day in bp.theory.DAY]
    bp.write(a.out,dict(plan='https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7681881313',source=bp.CFG['method'],blocks=rows,
         metrics=['rms_bistatic_error_m','maximum_absolute_bistatic_error_m','squared_phase_coherence_at_central_frequency'],
         coordinate_order='azimuth row, range column. Positive from the port projection to the alternative, before integer rounding.',
         limit='Across the whole pulse block. Point-target orbit calculation, not an empirical phase measurement or a motion model.'))
    for r in rows:print(r['day'],r['start'],r['max_whole_mid_px'],r['min_whole_coherence'])

