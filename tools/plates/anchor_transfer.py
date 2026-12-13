"""Test a two-scale reading of the authors' public calibration, conditional on one vertical path.

This diagnostic uses only printed distances and diagram endpoints, never a new subsurface measurement.
Run with --check to compare against the saved audit. No raw video or satellite product is needed.
"""
from pathlib import Path
from itertools import product
import argparse
import json
import math

D=Path(__file__).resolve().parent
OUT=D/'anchor_transfer.json'
SOURCES=dict(
    conference='https://youtu.be/GTfgqGklnJQ?t=808',
    slide='https://youtu.be/fVsOidEbDYI?t=44',
    september='https://youtu.be/IQ_S118_rxU?t=2176',
    material='https://youtu.be/IQ_S118_rxU?t=2233',
    half_aperture='https://youtu.be/IQ_S118_rxU?t=2004',
    pixels='https://youtu.be/YVr8nkbian8?t=4032',
    paper='https://www.mdpi.com/2072-4292/14/20/5231',
    status='https://www.mdpi.com/2072-4292/18/16/2679',
    drawing='https://youtu.be/x8QMW2i-iSA?t=4176',
    wells='https://www.ldolphin.org/egypt/egypt2/index.html#ivd4',
    samples='https://doi.org/10.1186/s40494-020-0356-9')


def read(name):
    return json.loads((D/(name+'.json')).read_text())


def mixture(v,slow,fast):
    # for fixed length fractions time adds. Averaging speeds would imply equal time weights.
    alpha=(1./v-1./fast)/(1./slow-1./fast)
    if 0<=alpha<=1:
        assert math.isclose(v,1./(alpha/slow+(1-alpha)/fast))
        return alpha
    return None


def trade(target,bottom,interval,upper):
    q=target/bottom
    vlo,vhi=target*upper/interval[1],target*upper/interval[0]
    return dict(factor=q,upper_assumed_m_s=upper,lower_needed_m_s=q*upper,lower_range_four_px=[vlo,vhi],
                fraction_slow_3000_6800=mixture(q*upper,3000,6800),
                fraction_slow_3000_6000=mixture(q*upper,3000,6000),
                upper_m_s_if_lower_3000=3000/q,upper_m_s_if_lower_4000=4000/q,
                upper_m_s_if_lower_6000=6000/q,upper_m_s_if_lower_6800=6800/q)


def compute():
    slide=read('turin_laser')
    a=slide['anchors']['apex_y']
    b=slide['anchors']['panel_bottom_y']
    h=slide['speaker_assumption_m']
    assert h==137
    shaft=read('bracket_results')['slides'][0]
    d1=h*shaft['lengths_px']['depth']/shaft['lengths_px']['height']
    bound=shaft['depth_limits_m']['4']
    speeds=read('velocity_results')
    vc=speeds['specimen_speeds_m_s']
    assert speeds['pulse_label_speeds_m_s'][0]==3000 and max(vc)==6800
    anchors=[3000,4000,4500,4800,5060,5310,6000,6800]
    assert set(vc).issubset(anchors)
    grid=[]
    for key,it in slide['interpretations'].items():
        y=it['base_y']
        unit=h/(y-a)
        bottom=unit*(b-y)
        assert abs(bottom-it['below_base_to_bottom_m'])<1e-5
        for tolerance in [4]:
            vals=[]
            for dx,dy,dz in product([-tolerance,tolerance],repeat=3):
                vals.append(h*(b+dz-y-dy)/(y+dy-a-dx))
            interval=[min(vals),max(vals)]
            assert all(abs(v-u)<1.e-5 for v,u in zip(interval,it['below_base_range_with_4px_changes']))
        for goal in [1200,1300]:
            for origin in ['apex','base']:
                target=goal-(h if origin=='apex' else 0)
                free=target/bottom
                ratios=[target/interval[1],target/interval[0]]
                f1=648/d1
                r1=[648/bound[1],648/bound[0]]
                common=[max(ratios[0],r1[0]),min(ratios[1],r1[1])]
                # Conditional stress test only. No evidence establishes shared depth columns or imaging geometry.
                dt=bottom-d1
                max_dt=interval[1]-bound[0]
                add=target-648
                second=dict(depth_after_648=add,nominal_remaining_time_in_upper_m=dt,
                            needed_factor=add/dt if dt>0 else None,largest_remaining_time_in_upper_m=max_dt,
                            best_case_factor=add/max_dt if max_dt>0 else None)
                grid.append(dict(reference=key,start=origin,total_m=goal,part_below_reference_m=target,
                  uniform_scale_m=bottom+(h if origin=='apex' else 0),time_in_upper_m=bottom,time_bounds=interval,
                  mean_scale_factor=free,range_with_four_px=ratios,
                  cases=[trade(target,bottom,interval,v) for v in anchors],
                  fraction_at_three_times_scale_if_remainder_one_times=(free-1)/2,
                  scale_for_648=f1,range_for_648_four_px=r1,common_factor=common if common[0]<=common[1] else None,
                  if_same_column_and_648_m_is_an_intermediate_point=second))
    all_bounds=[]
    for speed in anchors:
        for top in anchors:
            all_bounds.append(dict(upper_m_s=top,lower_m_s=speed,apparent_648_m=d1*speed/top,
                                   distances_m=[(r['total_m']-r['part_below_reference_m'])+r['time_in_upper_m']*speed/top for r in grid]))
    return dict(sources=SOURCES,scope='Retrospective dimensional tests of figures, not a correction to the historical claims. Pick a stated origin first.',
        conditions=['Use 137 m for the upper section. Keep the scale direction fixed. Ignore tilt, ray bending and paths outside the panel.',
            'If vertical pixel count is proportional to one common acoustic travel time or phase at one frequency, use the harmonic-mean speed on each segment.',
            'Under that hypothetical mapping, lower length equals upper height times pixel ratio times speed ratio. Delay factors common to both segments cancel.',
            'September lists example speeds in granite, water and air of 4000, 1400 and 342 m/s. No measured vertical distribution is supplied.',
            'The Turin illustration compares 1 and 3 cm per image square as a warning. It does not claim those values were measured. The inferred fraction here counts rows.',
            'The 3000 m/s check is a short local P path. The five backing-stone values are laboratory tests. None identifies an effective speed below the monument.',
            'Separate 648 m and 1200 m illustrations need not share a column, azimuth, datum or exposure. The joint test applies only if they do.',
            'A four-pixel bound moves each observed endpoint in either direction. It does not model projection errors or assign probabilities.'],
        display=dict(height_m=h,first_plate_depth_equivalent_m=d1,first_plate_bounds_m=bound,
                     anchors=grid,velocity_pairs=all_bounds),
        paper=dict(where='Table 1, Sections 3.1, 4, 5.2 (p. 21), 5.19 (p. 36). The journal retracted the paper. The authors disagree.',
                   full_Hz=22000,used_fraction=.5,nominal_platform_speed_m_s=7000,
                   ideal_first_zero_along_track_m=[7000/22000,7000/11000],
                   caution='Velocity divided by Doppler bandwidth is an idealized along-track scale. Projection, taper and resampling can change it. It does not set the vertical scale.',
                   spoken_m=[.8,1.6],publication_nominal_m_per_pixel=1.,
                   if_same_native_pixel_count_ratio=1.6,
                   printed_pulse_Hz=2000,printed_period_ms=.23,period_from_rate_ms=1000/2000,rate_from_period_Hz=1000/.23,
                   published_example_m=[v*650000/(2*f*aperture) for v,f,aperture in [(6000,12500,42000),(6000,25000,42000),(6000,25000,84000)]],
                   manual_reference='The CAD dimensions also use the known base length. An algorithmic resolution, displayed pixel step and manual drawing scale need not be equal.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    r=compute()
    if a.check:
        assert json.loads(OUT.read_text())==r
    else:
        with OUT.open('x') as f:f.write(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n')
    for q in r['display']['anchors']:
        print(q['reference'],q['start'],q['total_m'],round(q['mean_scale_factor'],4),round(q['cases'][1]['lower_needed_m_s']),q['common_factor'],
              q['if_same_column_and_648_m_is_an_intermediate_point']['best_case_factor'])

