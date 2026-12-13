"""Recount the supplied May bridge, pulse, map and public screen records.

No downloads. The authoritative sources and decision rules are linked in
data/crosschecks.json. Arithmetic here is separate from the signal processing.
See also https://github.com/kravtsovd/giza-radar-check/issues/6 and issues 7, 18, 20, 22 and 23.
"""
import json
from pathlib import Path
from collections import Counter
from math import floor, dist
from itertools import product

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'/'evidence'
def read(x,folder=DATA):
    return json.loads((folder/(x+'.json')).read_bytes())

def map_checks():
    records=read('osiris/coherence_AB')['cases']
    rows=[(case,name,step,r) for case,line in records.items() for name,bank in line['banks'].items()
          for step,r in bank['gates'].items()]
    assert len(rows)==56
    entries=[row[-1]['comparison'] for row in rows]
    assert sum(o['cells'] for o in entries)==312816
    assert sum(o['changed_support'] for o in entries)==0
    assert max(o['largest_absolute_difference'] for o in entries)<2.19e-7
    assert {(i,j,k) for i,j,k,v in rows if v['passes']}=={
        ('raw','B','10'),('raw','A','5'),('raw','B','5'),('noise','B','5')}
    pos=records['raw']['banks']['B']['gates']['10']
    assert (pos['position'],pos['depth_m'])==(143,13.25)
    checks=read('osiris/campbell/field_controls')['banks']
    for key,extra in [('A','permutazione_1906'),('G','parallela_-120')]:
        d=checks[key]['records']
        assert len(d)==18 and not any(k['p10']['passes'] for k in d.values())
        assert [k for k,v in d.items() if v['p5']['passes']]==[extra]
        assert max(x['test_max'] for x in d.values())<4.67e-10
    ran=read('osiris/closure/controls')['results']
    for mode in ('sweep','fine'):
        assert ran[mode]['noise']['passes']
        for k in ('raw','after_reference'):
            for c in ran[mode].values():
                w=c['total'][k]
                assert w['meets']==(w['T']['passing']>=11 and all(p['error']<.5 for p in w['peaks']))
            g=ran[mode]['noise']['total'][k]
            assert g['all']['passing']==149 and g['T']['passing']==21
            assert g['all']['median']<ran[mode]['raw']['total'][k]['all']['median']
    cases=read('osiris/closure/exact')['sweep']
    assert sorted(map(int,cases))==[*range(4,21,2),30,40,60,80]
    for n,v in cases.items():
        assert v['passes']
        assert [v['total'][k]['all']['passing'] for k in ('raw','after_reference')]==([148,146] if n=='80' else [149,149])
    print('Osiris: 56 maps, 312816 cells and 13 even offsets. Campbell: 36 cases.')

def pulse_checks():
    # pass counts are tied to the original amplitude and direction. Summing over reversed calls would change the claim.
    q=read('clock/spoken_details')
    for t in q['time_capacity'].values():
        for z in t['frequencies']:
            assert 1+2*floor(t['T_s']*z['hz'])-t['samples']==z['free_at_least']
    assert sum(row['recovered'] for row in q['controls'].values())==96
    assert not any(row['full_rule'] for row in q['controls'].values())
    w=read('clock/directions')['lines']['2.0']
    for k,ratio in zip(['capella-cphd-sep','capella-cphd-oct','tied'],[4939,4020,18.90]):
        sv=w[k]['full']['s']
        assert len(sv)==6 and abs(sv[0]/sv[-1]-ratio)<(.005 if k=='tied' else .5)
    added=[v for t in read('clock/constant')['days'].values() for v in t['controls']]
    assert len(added)==4*768
    assert Counter(v['point'] for v in added if v['passes'])=={'phase':768,'fixed':8}
    for key,number in [('chirp',382),('geo_vacuum',382),('geo_plus',382),('geo_anchor',379)]:
        trial=read('clock/'+key)
        raw=[v for t in trial['inputs'].values() for v in t['measured']]
        assert len(raw)==128 and all(v['call']!='signed' for v in raw)
        if key=='chirp':assert sum(v['call']=='reverse' for v in raw)==2
        for db,count in [(0,number),(20,384)]:
            rows=[v for day in trial['inputs'].values() for v in day['controls'] if v['db']==db]
            assert len(rows)==5*384
            pos=Counter(v['input'] for v in rows if v['call']=='signed')
            assert pos['signed']==count
            if key=='chirp':assert pos['frozen']==(2 if db==0 else 0)
    q=read('clock/brightness')
    code=str(q['codes'].index('signed'))
    for k,z in q['paths'].items():
        for dose,summary in z['totals'].items():
            rows=[v['calls'] for t in z['inputs'].values() for v in t['controls'] if v['dose']==dose]
            assert len(rows)*8==summary['n']==(128 if dose=='observed' else 384)
            for ix,label in enumerate(q['labels']):
                assert sum(s[ix].count(code) for s in rows)==summary['positive'][label]
            assert summary['pass_rule']==(dose=='1')
        assert [z['totals'][s]['positive']['signed'] for s in ['1','0.1','observed']]==[382,35 if k=='vacuum' else 36,0]
    print('Pulse: 4 sampling records, 128 cases on each of 4 paths, 2 sensitivity sweeps.')

def bridge_checks():
    m='shaker/bridge/'
    v=read(m+'native')['alignment']['held_tiles']
    assert v['n']==117280 and v['correlation']>.999928
    n=0
    for series in read(m+'charts').values():
        for r in series['table']:
            a=r['measured']
            for observed,predicted in zip(r['printed'],[a['time'],a['spectrum']]):
                assert abs(observed-predicted)<.000024
                n+=1
            assert a['band']<a['spectrum']
    assert n==12 and len(read(m+'fit_rows'))==2304
    tests=read(m+'bridge_tandem_mixture')
    keys=list(tests['pairs'].values())
    assert len(keys)==2
    for dose,joint in tests['joint'].items():
        for label in ['moving','still']:
            a,b=[v['results'][dose][label]['passed'] for v in keys]
            hits=sum(a[i][j] and b[i][j] for i,j in product(range(8),repeat=2))
            assert hits==joint[label]==(64 if label=='moving' and float(dose)>=30 else 0)
    print('Bridge: 12 chart scores and 8 levels of moving and stationary additions.')

def screens():
    folder=ROOT/'tools'/'plates'
    grid=read('pitch_grid',folder)
    # Integer tenths, rounded half up. The exhaustive finite check complements the analytical range in pitch_grid.py.
    for table,lo,hi in [('1',298,364),('2',482,632)]:
        d=grid['arithmetic']['tables'][table]['records']
        def matches(n):
            return all((24000*n+v['bin']*(n-1))//(2*v['bin']*(n-1))==round(10*v['printed_m']) for v in d.values())
        assert [n for n in range(52,2049) if matches(n)]==list(range(lo,hi+1))
    s=grid['screen']
    assert [(s['primary'][k]['top'],s['primary'][k]['rank']) for k in 'HOV']==[(13,19),(13,10),(15,3)]
    assert len(s['grid'])==270
    assert not any(all(p['match'] for p in row.values()) for row in s['grid'].values())
    v=read('screen_paths',folder)
    red=v['red']
    assert abs(dist(red['median_WN_m'],red['film_WN_m'])-6.37)<.01
    assert len(v['comparison'])==2
    assert min(x['measurement']['held_RGB_green'][1] for x in v['comparison'])>.9916
    media=read('media/screening',ROOT/'data')
    records=media['records']
    assert len({q['id'] for q in records})==len(records)==media['count']
    assert sum(len(q.get('examined_s',[])) for q in records)==media['totals']['frames']
    assert sum(bool(q.get('captions')) for q in records)==media['totals']['captions']
    assert sum(not q.get('captions') and not q.get('listening') for q in records)==media['totals']['gap']
    print('Screens: 6 pitch entries, 270 settings, 2 broadcast frames,',len(records),'video records.')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    map_checks()
    pulse_checks()
    bridge_checks()
    screens()
