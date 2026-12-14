"""Independent arithmetic checks of excavation, moving target and source records.
Use Python 3.12 without -O. Public protocols in data/crosschecks.json and
https://github.com/kravtsovd/giza-radar-check/issues/30, 25, 35, 37 and 40.
This reads sensor results. It does not synthesize radar pulses.
"""
from pathlib import Path
from statistics import mean, median
from math import tan, pi, atan, isclose
from collections import defaultdict
from hashlib import sha256
import json

ROOT = Path(__file__).resolve().parents[1]
def load(name):
    return json.loads((ROOT / (name + '.json')).read_bytes())

def digest(name):
    return sha256((ROOT / name).read_bytes()).hexdigest()


# the building, not a single shaft, is excluded from the median. These groups overlap across trials.
def surveys():
    for label, n, h, m in [('main',55,20,50),('supplement',28,7,27),('south',23,7,17),('wall',23,7,17)]:
        folder = 'data/evidence/holdout/' + label + '/'
        out = load(folder + 'score')
        rows = out['rows']
        assert len(rows) == n == len({r['id'] for r in rows})
        assert digest(folder + 'forecast.json') == out['forecast_sha256']
        case = out.get('combined', out.get('field'))
        assert all(case['decision'][x]=='failed' for x in ('association','useful_metres'))
        assert all(case['decision']['quality'].values())
        for name, hits in [('center',h),('baseline',m)]:
            errors = []
            by_group = defaultdict(list)
            for row in rows:
                prediction = row['estimates_m']['center'] if name=='center' else median(
                    q['measured_m'] for q in rows if q['group'] != row['group'])
                err = abs(row['measured_m'] - prediction)
                by_group[row['group']].append(err)
                errors.append(err)
            assert sum(e<=3 for e in errors) == hits
            assert case[name]['hits'] == {str(i):sum(e<=i for e in errors) for i in (1,3,5)}
            assert len(by_group) == case['buildings']
            assert isclose(mean(errors), case[name]['mae_m'])
            assert isclose(mean(map(mean,by_group.values())), case[name]['group_balanced_mae_m'])
        print(label, 'within 3 m:', h, 'vs', m, 'of', n)


def moving():
    src = 'data/evidence/shaker/'
    fixed = src + 'adjusted/'
    align = load(src+'rotor_alignment')
    grouped = defaultdict(int)
    assert len(align['rows'])==48 and isclose(align['trial_hz']/align['header_hz'],5/6)
    for r in align['rows']:
        ctrl = [*r['displaced'],r['opposite'],r['reversed'],r['nominal']]
        accepted = r['coherence']>=.55 and r['rho']>=.55 and r['coherence']>max(ctrl)
        assert accepted == r['passed']
        grouped[r['angle']] += accepted
    assert sorted(grouped.values()) == [7]+[8]*5
    trials = dict(load(src+'motion_grid')['results'])
    trials.update({r['day']:r['trial'] for r in load(src+'motion_transfer')['tests']})
    assert len(trials)==9
    assert {k for k,r in trials.items() if not r['passed']} == {'20220605','20240205'}
    for k,r in trials.items():
        assert len(r['rows'])==24
        if r['passed']:
            step = 5/6 if k in ('20230308','20230207','20230321') else 1
            assert r['wins']==[24,24] and isclose(step,r['prediction']) and isclose(step,r['summary']['best'])
    data = load(fixed + 'rotor_result')
    keep = []
    for row in data['primary']['rows']:
        t = row['target']
        best = max([r['test'] for r in row['controls']] + [row['reverse']['test']])
        success = t['train']>=.2 and t['test']>=.15 and abs(t['phase_error_deg'])<=45 and t['test']>best
        assert success==row['passed']
        if success:
            keep.append((row['name'],round(t['rpm'],2)))
    assert keep==[('WT5',5.6)] and not data['passed']
    accel = load(fixed+'rotor_accel_result')
    assert accel['counts']==[0,0,0] and not accel['farm_passed']
    series = sorted(load(fixed+'rotor_dose_result')['series'],key=lambda x:(x['presence']!='continuous',x['db']))
    assert [x['outcome']['counts'][0]for x in series] == [0,6,8,8,0,0,0,0]
    assert [x['proximity']['inside_search_and_found'] for x in series] == [181,1067,3866,4153,0,0,0,0]
    print('Rotor: 47/48 points, 7/9 intervals, 1/8 phase predictions and eight signal doses.')


def recordings():
    data = load('tools/plates/podcast_overlap')
    rows = [v['correlation'] for k,v in data['same_file'].items() if k!='identical']
    assert len(rows)==7 and min(rows)>.99999 and not data['same_file']['identical']
    for k,h,n in [('wNVvHiTeT00',14,14),('zhpa8LK2Trw',12,13)]:
        b=data['clips'][k]['blocks']
        assert len(b)==n and sum(abs(x['score'])>.5 for x in b)==h
    exact=11*pi-atan(1/(2*pi))
    assert isclose(1/tan(exact),-2*pi,abs_tol=1e-12) and round(exact,1)==34.4
    assert round(1/tan(34.4),6)==-6.295839 and abs(1/tan(34.4)+2*pi)>.012
    print('Audio: seven passages, 27 clip blocks, cot(34.4) and the nearby root',exact)


def color_and_height():
    data=load('tools/plates/palette_platform')['linux']['results']
    assert set(data)=={'24','25','26','27'}
    assert all(v['ref']==v['gcc']['values'] and v['gcc']['unequal_all']==0 for v in data.values())
    assert sum(v['all']for v in data.values())==2658983
    assert sum(v['used']for v in data.values())==2512809
    assert sum(v['apple']['unequal_valid']for v in data.values())==417723
    bounds=load('tools/plates/palette_direct')
    for mean_type,last in [('global',53),('per_transition',54)]:
        b=bounds['24'][mean_type]
        assert b['lags']==list(range(50,last+1)) and b['repeats']==88 and b['max_error']<5e-16
    for fig,before,after in [('24',22,15),('26',135,171)]:
        assert bounds[fig]['saved'][0][0]==before
        assert bounds[fig]['orders'][fig+'_V_global'][0][0]==after
    king=load('data/evidence/king/transfer_result')
    control=king['both']['King']
    assert king['guard_king']==[31,32,31] and control['location'] and not control['height']
    assert control['signed_heights_passing_both']==[-28.,43.,43.5]
    assert not king['transfer'] and not king['metric']
    print('Four color fields; 176 spacing bounds. King passes the location check only.')


def rays():
    import csv
    src='data/evidence/khafre/muons/'
    with (ROOT/(src+'directions.csv')).open() as f:
        use=[r for r in csv.DictReader(f) if int(r['predicted'])>30]
    tested=load(src+'outer182c')
    assert len(use)==tested['inner']+tested['rest']==750
    assert sum(int(r['observed']) for r in use)==tested['observed']==648332
    assert tested['inner_observed'] + tested['rest_observed']==tested['observed']
    fits=[c for r in tested['sites'].values() for c in r['cases'].values()]
    assert len(fits)==28
    for part in ['inner','outer','refit']:
        for site in tested['sites'].values():
            for label,case in site['cases'].items():
                reference=tested['null'][label.split('/')[1]]
                assert isclose(case['fit'][part]-reference[part],case['change'][part],abs_tol=1e-9)
    assert any(c['change']['inner']<0 for c in fits)
    assert all(c['change']['outer']>0 and c['change']['refit']>0 for c in fits)
    for letter,want in [('a',-1.33),('b',-.70),('c',-.72)]:
        solutions=load(src+'density194'+letter)['sites']['lower_mouth_tip']['lower']['curves']['2']
        result=solutions['product3']
        delta=result['air']['fit']['cost']-result['solid']['fit']['cost']
        assert isclose(delta,result['delta']) and round(delta,2)==want
        assert isclose(result['air']['selected'],.15)
        if letter=='a':
            assert round(solutions['original']['no_compensation'],2)==674.64
            assert round(solutions['original']['delta'],2)==8.47
    print('Muon: 750 bins with 648332 counts, 28 extra-angle checks and three density fits.')


def seismic():
    p='tools/plates/'
    top=load(p+'cosc1_first')
    picks=top['first']
    assert len(picks['curve_ms'])==1236 and picks['n_check']==790
    assert all(abs(r['monotone_ms']-r['expected_ms'])<=r['tolerance_ms'] for r in picks['anchors'])
    assert len(picks['anchors'])==5 and round(picks['test_depth_mae_m'],2)==27.72
    assert top['depth']['t_ms']==415 and not top['depth']['within_allowance']
    nxt=load(p+'cosc1_target')
    assert all(v['t_ms']==748 for v in nxt['peaks'].values()) and not nxt['targeted_pass']
    slopes=load(p+'cosc1_slopes')
    grid=slopes['grid']
    candidates=[(value,grid['first_ms']+j*grid['step_ms'],s) for s,row in zip(grid['slopes'],grid['score']) for j,value in enumerate(row)]
    assert len(candidates)==61*131 and not slopes['passed']
    assert max(candidates)[1:]==(738,-1.)
    assert max(q for q in candidates if q[2]==1)[1]==754
    for c in slopes['checks']:
        times={s:v for v,t,s in candidates if t==c['t']}
        assert max(times,key=times.get)==c['best_slope']==-1.
        assert isclose(times[1],c['up']) and isclose(times[-1],c['down']) and c['up']<c['down']
    fp=load(p+'fp_transfer')['common_hours']['FP01']['selected']
    for r,hour,short in zip(fp,[(329,161),(285,103)],[(19740,3988),(17100,3022)]):
        for tag,(n,h) in [('hour',hour),('short',short)]:
            stats=r[tag]['picks']
            assert sum(stats['wins'])+stats['outside']==stats['n']==n and stats['hit']==h
            assert sum(stats['rank_counts'])==n
    assert len(fp)==2
    print('Borehole: 1236 picks, 7991 directional scores. Passive: 614 common hours at FP01.')

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    surveys()
    moving()
    recordings()
    color_and_height()
    rays()
    seismic()
