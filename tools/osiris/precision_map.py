"""Cross-check Canini's 12 December scores from ICEYE X50, including control lines.

Read only plain numeric arrays and named CSV members of the hash-pinned public
archive. The registration here comes from sweep.py and remeasure.py. The focus
uses the local complex harmonic solution in focus.py. The reference maps do
not enter either calculation. See DIRECT and the protocols inside the package.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import csv
import io
import hashlib
import json
import zipfile
from scipy import ndimage, stats
import numpy as np
import focus
import x50
import sweep

DIRECT = 'https://www.accadradinuovo.com/Lab/giza_sar/pozzo_12dic/pozzo_12dic.zip'
PACKAGE = '0e8d92cf8323e911c03a9cd44dec7c7cd21016ae25727270f94ae20085cc443f'
DEPTH = np.arange(1.25,50,.5)
GATES = (10,5)
BOXES = ((137,143,5.3,8.2),(134,143,19.3,22.1),(131,143,28.2,33.5))
BANKS = {'A':('sweep',2.),'G':('fine',2.),'B':('sweep',88.57),'F':('fine',88.57)}
LABELS = {'raw':'vera','c1':'c1','c2':'c2','noise':'rumore'}


def record(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def correlation(x,y):
    a,b=np.asarray(x,float).ravel(),np.asarray(y,float).ravel()
    return float(np.corrcoef(a,b)[0,1]) if np.ptp(a) and np.ptp(b) else None


def field(m,start):
    # movement changes all three windows together. The connected mass stops at the target boundary.
    assert start>=0 and start+48<=len(m) and m.shape[1]==len(DEPTH)
    search=m[start:start+48].astype(float)
    focus_area=search[-21:]
    quiet=search[:21]
    a=float(focus_area.sum())
    b=float(quiet.sum())
    r,c=map(int,np.unravel_index(search.argmax(),search.shape))
    peak=float(search[r,c])
    thickness=0
    fraction=0.
    extent=None
    if r>=27 and peak:
        labels,_=ndimage.label(focus_area>0,np.ones((3,3),bool))
        flag=labels==labels[r-27,c]
        cols=np.where(flag.any(axis=0))[0]
        thickness=len(cols)
        fraction=float(focus_area[flag].sum()/a)
        extent=[float(DEPTH[i]) for i in (cols[0],cols[-1])]
    ok=a>0 and a>=2*b and 34<=r<=44 and fraction>=.5 and thickness>=4
    return dict(passes=bool(ok),mass=a,background=b,above_zero=int((focus_area>0).sum()),
                quiet_above_zero=int((quiet>0).sum()),position=(r+start if peak else None),
                depth_m=(float(DEPTH[c]) if peak else None),peak=peak,depth_rows=thickness,
                connected_share=fraction,depth_extent=extent)


def levels(m):
    return [float(np.sum(m[a:b+1,(DEPTH>=lo)&(DEPTH<=hi)],dtype=np.float64)) for a,b,lo,hi in BOXES]


def shifts(m):
    rows=[field(m,i) for i in range(102)]
    which=[i-101 for i,r in enumerate(rows) if r['passes']]
    distinct=sorted(set((rows[i+101]['position'],rows[i+101]['depth_m']) for i in which))
    return rows,dict(passing=len(which),total=len(rows),offsets=which,peak_locations=distinct,
                     greatest_mass=max(r['mass'] for r in rows),outside_at_least=sum(r['mass']>=rows[-1]['mass'] for r in rows[:81]))


def contrast(x,y):
    assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
    a=x>0
    b=y>0
    union=int((a|b).sum())
    return dict(cells=int(x.size),changed_support=int((a!=b).sum()),
                shared_positive=int((a&b).sum()),union=union,
                jaccard=float((a&b).sum()/union) if union else None,
                r=correlation(x,y),largest_absolute_difference=float(np.max(abs(x.astype(float)-y))))


def from_archive(z,kind,case,p):
    if kind not in 'AGB' or case not in LABELS and not case.startswith('perm'):
        return None
    name='griglia' if kind=='G' else 'interno'
    group='vera' if case=='raw' else 'controlli'
    file='esiti/'+name+'_'+group+'.npz'
    key=f'{kind}_{LABELS.get(case,case.removeprefix("perm"))}_P{p}'
    with np.load(io.BytesIO(z.read(file)),allow_pickle=False) as d:
        np.testing.assert_array_equal(d['z'],DEPTH)
        m=d[key]
    assert m.shape==(57,98)
    return file,key,m


def geometry(args):
    scene=x50.scene(args.iceye)
    try:
        return x50.scale(scene,slice_hz=-.5)
    finally:
        scene.f.close()


def raw(args,kind,case):
    mode,gap=BANKS[kind]
    item='raw' if case.startswith('perm') else case
    folder=args.coarse if mode=='sweep' else args.fine
    src=folder/(mode+'_'+sweep.name(item,gap,850)+'.npz')
    if mode=='fine':
        x50.check(src,src.with_suffix('.sha256').read_text().split()[0])
    with np.load(src,allow_pickle=False) as data:
        audit=json.loads(str(data['tracking']))
        assert audit['gap_Hz']==gap and audit['bins']==850 and audit['grid_disagreements']==0
        assert str(data['case'])==item
        v=data['raw']
        assert v.shape==(169,1701,5)
        signal=focus.correct(dict(raw=v,spacing=data['spacing']))
        if case.startswith('perm'):
            seed=int(case.removeprefix('perm'))
            assert 1901<=seed<=1910
            signal=signal[:,np.random.default_rng(seed).permutation(signal.shape[1])]
        return dict(input_sha256=record(src),direct_grid=audit,step_s=float(data['delta'])),signal,v


def per_axis(a,b):
    d=b-a
    return dict(r=correlation(a,b),rms_coarse=float(np.sqrt(np.mean(a*a))),rms_fine=float(np.sqrt(np.mean(b*b))),
                rms_change=float(np.sqrt(np.mean(d*d))),p95_change=float(np.quantile(abs(d),.95)),
                maximum_change=float(np.max(abs(d))),at_least_half_coarse_step=int((abs(d)>=.005-1e-10).sum()))


def compare_traces(a,b):
    test={}
    for k,axis in enumerate(['azimuth','range']):
        x,y=a[:149,:,k],b[:149,:,k]
        f,g=a[:149,:,k+3],b[:149,:,k+3]
        test[axis]=dict(total=per_axis(x,y),context=per_axis(f,g),
                        residual=per_axis(x-f,y-g),ticks=int(f.size),zero_context_steps=[int((v==0).sum()) for v in (f,g)],
                        alignment_change_vs_total=correlation(g-f,y-x))
    return test


def evaluate(args,opened,reference,scale,kind,case):
    info,y,track=raw(args,kind,case)
    maps,checks=focus.focus(y,scale,info['step_s'],w=1300,z=DEPTH,boundary=0.,ratios=(.3,),
                           positions=(),check=True,lambda_m=.0807)
    info.update(max_direct_fit_error=max(checks),gates={})
    base=maps['b0.3']
    bounded={}
    for p in GATES:
        local=focus.support(base[92:],p)
        full=focus.support(base,p)
        assert np.array_equal(local[9:],full[101:])
        bounded[str(p)]=local
        moved,overview=shifts(full)
        r=info['gates'][str(p)]=dict(**moved[-1],levels=levels(full),translations=overview)
        source=from_archive(opened,kind,case,p)
        if source:
            fn,key,m=source
            r['comparison']=dict(source=fn,member=key,**contrast(m,local))
        if kind=='G' and case in LABELS or kind=='G' and case.startswith('perm'):
            expected=[reference[(LABELS.get(case,case),p,i-101)] for i in range(102)]
            flags=sum(int(e['esito'])!=int(v['passes']) for v,e in zip(moved,expected))
            rel=max(abs(float(e['T'])-v['mass']) for v,e in zip(moved,expected))
            r['translation_comparison']=dict(rows=102,disagree=flags,max_abs_mass_change=rel)
    return info,track,bounded


def run(args):
    x50.check(args.archive,PACKAGE)
    scale=geometry(args)
    cases=list(args.cases)
    if args.shuffle:cases.extend(['perm'+str(seed) for seed in range(1901,1911)])
    all_data=dict(source=DIRECT,source_sha256=PACKAGE,
                  procedure=['PROTOCOLLO_INTERNO.md','ADDENDUM_GRIGLIA.md','regola_traslata/PROTOCOLLO.md'],
                  translation_table='regola_traslata/traslata.csv',support='positive score, b/a > .30, at least P adjacent positions',
                  dt_model='16.193 / (0.746 * processing PRF)',wavelength_m=.0807,
                  velocity_assumption='single layer',grid_m=DEPTH.tolist(),local_positions=[92,148],
                  statement='These are reconstruction coordinates. A registration grid is not a calibration of physical depth.',
                  cases={})
    results=all_data['cases']
    with zipfile.ZipFile(args.archive) as z:
        reference={(v['serie'],int(v['P']),int(v['d'])):v for v in
                   csv.DictReader(io.StringIO(z.read(all_data['translation_table']).decode()))}
        assert len(reference)==14*2*102
        for case in cases:
            q=results[case]={'banks':{},'precision_effect':{}}
            for first,second in [('A','G'),('B','F')]:
                before=None
                for k in [first,second]:
                    if k not in args.banks:continue
                    item,series,maps=evaluate(args,z,reference,scale,k,case)
                    q['banks'][k]=item
                    summary=item['gates']['10']
                    print(case,k,'P10',summary['passes'],summary['above_zero'],summary['position'],summary['depth_m'],
                          'starts',summary['translations']['passing'],'different mask cells',summary.get('comparison',{}).get('changed_support'))
                    if k==first:before=(series,maps)
                    elif before is not None:
                        q['precision_effect'][str(BANKS[k][1])]=dict(
                            field=compare_traces(before[0],series),
                            support={p:contrast(before[1][p],maps[p]) for p in maps})
    text=json.dumps(all_data,indent=2,allow_nan=False)+'\n'
    if args.out.exists():
        assert args.out.read_text()==text
    else:
        with args.out.open('x') as f:f.write(text)
    print(record(args.out),args.out.name)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for opt in ['iceye','archive','coarse','fine','out']:parser.add_argument('--'+opt,required=True,type=Path)
    parser.add_argument('--cases',nargs='+',default=['raw'])
    parser.add_argument('--banks',nargs='+',choices=list(BANKS),default=list(BANKS))
    parser.add_argument('--shuffle',action='store_true')
    run(parser.parse_args())
