"""Recount image, sound and map checks from the numerical records. Standard library only.
Source links for each result: data/crosschecks.json and research threads
https://github.com/kravtsovd/giza-radar-check/issues/26 to 29, 5 to 8.
"""
from pathlib import Path
from statistics import median
import hashlib,json
from math import isclose
ROOT=Path(__file__).resolve().parents[1]
def read(name):
    return json.loads((ROOT/(name+'.json')).read_bytes())
def data(name):
    return read('data/evidence/'+name)

def movie():
    # measure the two heights against the same zero. The film and the paper show the same drawing.
    table=read('tools/plates/khufu_read')['models']['free']
    rows=[s for s in table['read'] if s['score']]
    assert len(table['read'])==40 and len(rows)==22
    passing=[abs(s['paper_m']-s['movie_m'])<=max(3,.10*s['paper_m']) for s in rows]
    assert sum(passing)==21 and passing==[s['agrees'] for s in rows]
    assert [s['paper_m'] for s,t in zip(rows,passing) if not t]==[126.086]
    text=table['text']
    assert abs(text['beam_center_m']-54.77823)<.001
    assert abs(text['beam_high_m']-59.27582)<.001
    images=data('plates/khufu_stills')['free']['connector']['checks']
    assert abs(images['22,42,43']['upper_mid_m'][2]-text['beam_high_m'])<.13
    valid=read('tools/plates/palette_ties')['masks']['valid']
    assert valid['different']==valid['different_from_repeat_colors']+valid['different_from_other_equal_distance']==130678
    assert valid['n']==831025 and valid['tied']==264137
    print('Graphics: 40 dimension labels, 22 comparisons, 3 stills and 831025 color choices.')

def sound():
    # ignore the two digital repeats and count the grid ranks directly.
    a=data('clock/sound_audit')
    s=a['single_period']
    assert s['top'][0]['index']==327 and abs(327*s['step_hz']-38.8803)<1e-8
    for k,n in [('all_20',13),('excluding_known_3_9',274)]:
        g=a['harmonics'][k]['grid']
        assert len(g)==1001 and 1+sum(t>g[500] for t in g)==n
        assert 3820+g.index(max(g))==3888
    resize=data('clock/resize')
    assert resize['pcm_codes_matching_all']==30000 and resize['minimax']<.5
    assert resize['maximum_pairwise_input_difference_bound_lsb']<1.079
    q=data('clock/sound_radar')['summary']['2.0']['None']
    assert (q['one_pass'],q['both'])==(2,[])
    assert all(x['motion']==0 for x in q['added'] if x['um']==100)
    t=data('clock/sound_local')['summary']['2.0'][0]
    assert not t['pairs'] and not t['singles'] and t['n']==80
    assert [x['pairs'] for x in t['controls']]==[0,40,0,40]
    z=data('clock/sound_spread')
    sep,octo=z['per_date_recovery_out_of_64']
    same=z['simultaneous_out_of_64']
    assert z['excursions_um'][-1]==100
    for j,limit in enumerate([None,None,50,20,6]):
        u=z['summary'][j]
        assert u['cut_um']==limit and u['db']==j*10-20
        for h in range(len(z['excursions_um'])):
            idx=[(i,k) for i in range(5) for k in range(8)]
            passed=sum(sep[i][j][h][k]*octo[i][j][h][k] for i,k in idx)
            assert isclose(passed/(40*64*64),u['independent'][h],abs_tol=1e-12)
            assert isclose(sum(same[i][j][h][k] for i,k in idx)/(40*64),u['synchronized'][h],abs_tol=1e-12)
        assert next((um for um,v in zip(z['excursions_um'],u['independent']) if v>=.8),None)==limit
    assert z['summary'][2]['frequency_cut'][0]==100
    b=data('clock/sound_umbra')['summary']
    assert b['wins']==[] and b['repeat']==0
    for spread in (True,False):
        assert [r['pairs'] for r in b['controls'] if r['spread']==spread and r['um']==100]==[3,39]
    assert data('clock/sound_umbra_check')['n']==400
    print('Audio: one block, 2002 ranks, 75 phase grids, 400 independent short-pass fits.')

def pulse():
    rows=data('clock/finite_score')['summary']['operators']
    assert set(rows)=={'flat','matched'}
    for r in rows.values():
        assert all(not hits for hits in r['measured']['signed'].values())
        assert [w['calls']['signed']['signed'] for w in r['summary']]==[36,382,384]
    p=data('clock/fixed_delays')['summary']
    assert sum(x['n'] for x in p)==1152 and sum(x['identical'] for x in p)==1150
    assert [x['counts']['two_delays']['signed'] for x in p]==[35,381,384]
    assert data('clock/ground_check')['table_cells_checked']==111
    print('Timing: two finite-pulse responses, 1152 rival pairs, 111 vibration table cells.')

def fields():
    # preselected disjoint positions for the March threshold swap.
    scenes=data('osiris/levels_summary')['scenes']
    changes=data('osiris/levels_influence')['dates']
    for key,want,peak in [('02-07',[0,8,22,57],279),('03-08',[0,9,0,82],241)]:
        for v in scenes[key]['models'].values():
            assert [x['count'] for x in v['real']]==[0,0] and v['planted']['count']==want[-1]
        p=changes[key]['results']['direct']['implant']['22.0']
        assert p['order']==['D_D','P_D','D_P','P_P']
        scores=dict(zip(p['targets'],zip(*p['all_counts'],strict=True),strict=True))
        assert list(scores[60])==want
        assert max(q[-1] for q in scores.values())==peak
        if key=='03-08':
            far=[scores[i] for i in range(112,139)]
            assert all(x==y==0 and z==b for x,y,z,b in far)
            assert sum(b[-1]>0 for b in far)==21 and sum(b[-1] for b in far)==42
    audit=data('osiris/run_audit')
    assert len(audit['stages'])==7 and audit['files']==349
    records=audit['comparisons']['legacy']['compared']
    assert len(records)==117 and sum(v['identical'] for v in records.values())==92
    assert sum(v['compared_cells'] for v in records.values())==10277424
    print('Shaft: two dates, 27 distant positions, seven steps and 10,277,424 map entries.')

def hawara():
    # recalculate the panel attribution from the excluded blocks and the dates from the scene votes.
    img=data('plates/hawara_matches')['records']
    assert len({x['id'] for x in img})==len(img)==121 and {x['flight'] for x in img}=={'ascending'}
    for i,target in enumerate(['2023-06-05','2023-05-24','2023-06-29','2024-01-26','2024-04-19','2024-06-30','2024-10-28']):
        matches=sorted(img,key=lambda f:-f['frames'][i]['held_texture'])
        assert matches[0]['date'][:10]==target and matches[0]['frames'][i]['held_texture']>.941
        assert matches[1]['frames'][i]['held_texture']<.344
        assert matches[0]['id']==max(img,key=lambda f:f['frames'][i]['fit_texture'])['id']
    test=data('plates/hawara_inputs')['records']
    assert len(test)==1331
    for k,bands in [('7',['vv','vh']),('8',['vv','vh']),('15',['vv'])]:
        for band in bands:
            subset=[x for x in test if x['panel']==k and x['band']==band]
            z=sorted(subset,key=lambda x:-x['held_texture'])
            assert len(z)==121 and z[0]['date']=='2023-06-29' and z[0]['held_texture']-z[1]['held_texture']>.1
            if k=='15':
                assert abs(z[0]['held_texture']-.823)<.001 and abs(next(q['held_texture'] for q in z if q['date']=='2023-07-06')-.007)<.001
    assert data('plates/hawara_qc')['native'][0]['n']==2760
    for series,n in [('transfer_vv',102),('transfer_vh',102),('historic_vv',300),('historic_vh',243)]:
        readings=data('plates/'+series)['records']
        assert len(readings)==n
        for side in ['east','west']:
            positives=passes=eligible=total=0
            for row in readings:
                v=row[side]
                c=v['target']['contrast_db']
                d=[q['contrast_db'] for q in v['controls'] if q['contrast_db'] is not None]
                assert len(d)==v['valid'] and len(v['controls'])==32
                vote=None if c is None or len(d)<24 else (c>0 and sum(w<c for w in d)*10>=len(d)*9)
                assert vote is v['passed']
                if row['track']==(58 if series.startswith('transfer') else 167):
                    total+=1
                    eligible+=vote is not None
                    positives+=c is not None and c>0
                    passes+=vote is True
            if series=='transfer_vv':
                assert total==58 and passes==57
                assert not any(x[side]['eligible'] for x in readings if x['track']==131)
            if series=='historic_vv':
                assert (total,positives,passes)==((108,97,34) if side=='east' else (108,106,59))
    days=data('plates/conditional')['days']
    for day in days:
        for k in ('blue','green','red','optical_mean','test_total_error'):
            for value in day['areas'][k].values():
                if day==days[0] or k in ('optical_mean','test_total_error'):
                    assert len(value['controls'])==32 and max(value['controls'])<value['contrast']
    print('Hawara: 847 + 1331 panel comparisons, 747 images by band and 3 optical dates.')
if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run with assertions enabled')
    movie()
    sound()
    pulse()
    fields()
    hawara()

