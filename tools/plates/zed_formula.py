"""Check numerical equalities independent of the images or video language.
Use Python 3.10+ with only the JSON next to this script. No tuning to site data.
"""
from pathlib import Path
from math import pi,prod,radians,sqrt,tan
import argparse,json

# literal equations and the nearest repair suggested by the slide's own decimals must be kept separate.
HERE=Path(__file__).resolve().parent
INCH=.0254


def mapping(row):
    ss=[sum(t*t for t in group) for group in row['digits']]
    frequencies=[2*s**(.5/pi) for s in ss]
    return dict(squared_lengths=ss,f=frequencies,page22_product=prod(row['printed22']),
                page23_product=prod(row['printed23']),no_rounding=prod(frequencies),
                stated=row['claimed23'],pi_times_22=22*pi,
                page23_max_rounding_range=[prod(v+e for v in row['printed23']) for e in [-.0005,.0005]],
                third_factor_needed_with_others_fixed=row['claimed23']/prod(row['printed23'][1:]),
                first_f_to_two_places=round(frequencies[0],2),truncated_to_two=int(frequencies[0]*100)/100)


def tones(s,m):
    a,b,f=s['room_hz'],s['vessel_hz'],s['target_hz']
    # Work in hundredths to separate exact identities from rounded agreements.
    def terms(k):
        return sorted((abs(v-round(100*f)),v,i,j)
                      for i in range(k+1) for j in range(-(k-i),k-i+1)
                      if i or j>0
                      for v in [abs(i*round(a*100)+j*round(b*100))])
    # Each residue has a unique j for each target sign. The best cost bounds every i worth checking.
    def exact(u):
        for i in range(u+1):
            for sgn in (1,-1):
                j,r=divmod(sgn*round(100*f)-i*round(100*a),round(100*b))
                if r==0:yield abs(i)+abs(j),i,j
    upper=min(exact(round(100*b)))[0]
    first,fi,fj=min(exact(upper))
    bounds=[dict(order=k,closest_hz=v/100,offset_hz=d/100,i=i,j=j)
            for k in [1,2,3,4,5,10] for d,v,i,j in [terms(k)[0]]]
    tested=[]
    for h in [b,m['f'][0],m['first_f_to_two_places'],f/a]:
        tested.append(dict(factor=h,product=a*h,water_m_if_h_is_ratio=1409.8/(a*h),
                           sidebands_hz_if_both_are_tones=[a-h,a+h]))
    return dict(spoken_product_hz_squared=a*b,dimensionless_factor_for_exact_128=f/a,
              rounded_inputs_product_range=[(a+d*.05)*(b+d*.005) for d in [-1,1]],
              interpretation=(
                'Multiplying frequencies is not a frequency. If one number is a ratio, the product is a frequency. '
                'For two pure sine inputs, the product signal has half-amplitude terms at the difference and sum. '
                'A modulated carrier can also remain present. A time-invariant linear response adds no new steady tone.'),
              sensitivity=tested,combination_rule='abs(i*32.90 + j*3.89), abs(i)+abs(j) <= order, i,j integers',
              nearest_combination=bounds,first_exact_order=first,first_exact_ij=[fi,fj],
              nonlinearity_limit='Algebra for the printed decimals only. A transient, independent drive or nonlinear mechanism can add components. No order proves they are present.')


def coffer(c,s):
    outer,inner=c['exterior_m'],c['hollow_m']
    mm=[[t*INCH for t in row] for row in c['petrie_planes_in']]
    fitted=[pi**2/4.32,4.32/(pi*sqrt(2)),pi/3]
    printed=[4*pi**2/5,3/sqrt(2*pi),5*pi/18]
    repair=[pi**2/5,3/(pi*sqrt(2)),5*pi/18]
    def volume(ext,inside):
        a,b=prod(ext),prod(inside)
        return dict(outer_m3=a,inside_m3=b,granite_m3=a-b,
                   outer_over_inside=a/b,hollow_minus_granite_l=(2*b-a)*1000)
    def neck(v):
        # Conditional Helmholtz sensitivity only. Filling, aperture and end correction are unmeasured.
        h=s['vessel_hz']
        return dict(hollow_m3=v,required_area_over_effective_length_in_m=v*(2*pi*h/s['speed_air_m_s'])**2,
                    f_hz_at_fixed_neck_if_ideal_gave_3_89=h*sqrt(prod(repair)/v))
    comparisons={}
    for key,(h,g) in c['petrie_hollow_then_granite_in3'].items():
        comparisons[key]=dict(hollow_minus_granite_in3=h-g,
            hollow_minus_granite_l=(h-g)*INCH**3*1000,hollow_excess_over_granite_pct=100*(h-g)/g,
            exterior_to_hollow=(h+g)/h,**neck(h*INCH**3))
    out=dict(literal_inner_m=printed,repair_inner_m=repair,ideal_outer_m=fitted,
        equation='outer pi^2/q, q/(pi*sqrt(2)), pi/3. q cancels. Inner pi^2/5, 3/(pi*sqrt(2)), 5*pi/18 reproduces the quoted ratio.',
        exterior_for_q=[dict(q=q,m3=pi**2/q*q/(pi*sqrt(2))*pi/3) for q in (1.,4.32,9.)],
        literal=volume(fitted,printed),repaired=volume(fitted,repair),
        slide_numbers=volume(outer,inner),petrie_mean_planes_as_box=volume(*mm),
        slide_minus_petrie_mm=[1000*(a-b) for a,b in zip(outer+inner,mm[0]+mm[1])],
        repair_minus_petrie_mm=[1000*(a-b) for a,b in zip(fitted+repair,mm[0]+mm[1])],
        petrie_bulk_methods=comparisons,
        fixed_neck_limit=('For a small air cavity with a specified opening, f is proportional to sqrt(A/(V L_eff)). '
            'Hold A/L_eff and sound speed fixed and change only the internal volume. '
            'This tests sensitivity. It is not a model of an uncovered or flooded coffer.'),
        ideal_neck=neck(prod(repair)),slide_neck=neck(prod(inner)))
    return out

def room(r,w,c,lh,p,b):
    a,d,z=r['A'],r['B'],r['C']
    area=a*d
    v=area*w['h_m']
    f=100*pi*pi/area
    side=p['printed_mean_in']*INCH
    rec=[dict(source=k,side_m=y,BO_m=y/sqrt(2),C_times_BO=z*y/sqrt(2),C_for_target=r['target']*sqrt(2)/y)
            for k,y in [('Livorno 4',lh['AB']),('Petrie p111',side)]]
    wanted=180/pi
    correction={}
    for key,g in [('no vessel',0.),('completely submerged closed exterior',c['repaired']['outer_m3']),
                   ('completely submerged open vessel full of same water',c['repaired']['granite_m3'])]:
        correction[key]=dict(room_water_m3=v-g,product_numeric=(v-g)*2*pi,
                    h_m_to_have_180_over_pi_m3=(wanted+g)/area)
    return dict(C_times_BO=z*r['BO'],C_times_Livorno_BO=z*lh['BO'],BO_m_for_target=r['target']/z,
        C_m_for_pi_cubed=pi**3/a,C_m_for_target=r['target']/r['BO'],
        half_diagonal=rec,third_side_range_m=[INCH*k for k in p['petrie_sides_in']],
        floor_area_m2=area,AC=a*z,pi_cubed=pi**3,BC=d*z,twice_pi_cubed=2*pi**3,
        AC_residual=a*z-pi**3,BC_residual=d*z-2*pi**3,BC_minus_2AC=d*z-2*a*z,
        tan_degrees=tan(radians(area)),tan_radians=tan(area),sqrt2=sqrt(2),
        sqrt_ABC=sqrt(area*z),one_hundred_pi_squared_divided_by_AB=f,
        implied_equality_if_sqrt_ABC_equals_that=dict(AB_cubed_times_C=area**3*z,ten_pi_to_fourth=(10*pi)**4),
        AB_cubed=area**3,hundred_pi_to_fourth=(100*pi)**4,sqrt_A=sqrt(a),
        water_m3_from_printed_dims=v,printed_product=w['water_m3']*2*pi,
        h_m_for_claimed_water=w['water_m3']/area,water_hypotheses=correction,
        acoustic_input_if_subtract_outer_m=z-b['exterior_m'][2],acoustic_input_if_subtract_water_m=z-w['h_m'],
        water_limits=('Uniform depth, no other objects and ideal coffer. A conditional displacement calculation only. '
          'At the depth on the slide the ideal coffer is fully submerged. A raised corner or lid would change it. '
          'This quantity has dimensions of volume. Multiplication by 2 pi does not turn it into an angle.'))


def compute(x):
    m=mapping(x['evideon'])
    h=tones(x['speech'],m)
    c=coffer(x['coffer'],x['speech'])
    q=room(x['cirie13'],x['cirie15'],c,x['livorno4'],x['third_pyramid'],x['coffer'])
    assert abs(c['repaired']['outer_over_inside']-2)<1e-12
    assert c['literal']['outer_over_inside']<1 and q['BC_minus_2AC']==0
    assert round(h['spoken_product_hz_squared'],3)==127.981
    return dict(sources=x['sources'],coordinates=m,tones=h,coffer=c,room=q)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    out=compute(json.loads((HERE/'zed_formula_inputs.json').read_text()))
    rendered=json.dumps(out,indent=2,allow_nan=False)
    if a.out:a.out.write_text(rendered+'\n')
    else:print(rendered)
