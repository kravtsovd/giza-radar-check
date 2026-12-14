"""A spring, a time delay, and a phase history.
https://github.com/kravtsovd/giza-radar-check/issues/40
Run python3 tools/plates/acoustic_clock.py from the root. Standard library only.
Arguments of exp are in radians. The calculations predict required values.
Nothing here measures a propagation time, surface displacement or speed at depth.
"""
from argparse import ArgumentParser
from pathlib import Path
from fractions import Fraction as Q
from itertools import product
from statistics import median
import json, math, hashlib

HERE=Path(__file__).resolve().parent
GEOM='f30abb210f6eabb586cd248b8a1e0716e0c993b8069a37325d62a17f679e3988'
SOURCES={
 'preprint':'https://arxiv.org/pdf/2208.00811#page=11',
 'paper':'https://www.mdpi.com/2072-4292/14/20/5231/pdf#page=14',
 'retraction':'https://www.mdpi.com/2072-4292/18/16/2679',
 'cited_68':'https://doi.org/10.1119/1.16011',
 'cited_68_scan':'https://aquahue.net/aquahue/papers/str_01.pdf#page=2',
 'scan_sha256':'cb60167daaf95a35370e2d86a8fd6c89d6ba0bd0bdc2968da78632932c2728e3',
 'preprint_and_paper_sha256':'pdf_results.json',
 'centroid':'https://www.youtube.com/watch?v=UlNtCrDEAFs&t=4405s',
 'clock_10_s':'https://www.youtube.com/watch?v=w0iwJKcc188&t=577s',
 'clock_15_s':'https://www.youtube.com/watch?v=6BBWf19RMAk&t=4203s',
 'density_answer':'https://www.youtube.com/watch?v=w0iwJKcc188&t=674s',
 'speed_answer':'https://www.youtube.com/watch?v=kIZw3wasi8M&t=1935s',
 'earth_material':'https://www.epa.gov/environmental-geophysics/seismic-velocities',
 'shallow_path':'https://www.ldolphin.org/egypt/egypt2/index.html#ivd4',
 'regional':'https://gi.copernicus.org/articles/8/29/2019/#section6',
 'coordinates':'../khafre/protocol.json',
 'geometry':'../khafre/geometry.py',
 'reported_scale':'https://fightingmonarch.com/wp-content/uploads/2025/04/official-khafre-project-press-release.pdf#page=5',
 'two_levels':'https://www.youtube.com/watch?v=6BBWf19RMAk&t=4129s'}
def spring():
    # keep L and L0 symbolic so changing the length unit cannot hide a stray r.
    # u=r/L. Expand (1+4u^2)^(-1/2) using rational arithmetic.
    c=[Q(1)]
    for k in range(1,6):
        c.append(c[-1]*4*(Q(1,2)-k)/k)
    assert c==[1,-2,6,-20,70,-252]
    # F/k = -4L u + 4 L0 u sum c[j]u^(2j). k is the spring stiffness.
    terms=[dict(power_u=2*j+1,coef_L=-4 if not j else 0,coef_L0=int(4*a)) for j,a in enumerate(c)]
    assert terms[1]['coef_L0']==-8 and terms[2]['coef_L0']==24
    return dict(variable='u = r/L. All coefficients give F/k in length units.',series=terms,
        fixes=[
         'Eq. 13 is odd in signed transverse displacement. Eqs. 14 and 15 insert an extra r in the first factor. This gives an even leading power and a wrong unit. The derivative at zero must be -4 k (L-L0)/L.',
         'At order five Eq. 14 gives 8 k L0 u^5. Direct expansion gives 24 k L0 u^5.',
         'The unnumbered intermediate line on p. 409 of ref. 68 also has a suspect first term. Its numbered Eq. 2 agrees with the cubic truncation from Eq. 13, including the linear term.',
         'Eq. 16 right side has units 1/s^2. It gives omega0 squared, as in ref. 68 Eq. 3.',
         'Use K=2 L0/[L^2 (L-L0)] for the coefficient multiplying r^2 when L>L0. Eq. 17 shows (L-L0) outside the fraction and reuses the stiffness symbol. K has units 1/m^2.',
         'For L=L0 the linear term is zero. Use the unfactored polynomial. The small-amplitude harmonic frequency vanishes for that model.',
         'For positive tension the repaired linear model determines 4(k/m)(1-L0/L). Multiplying L and L0 by the same factor preserves this combination even at fixed k/m.',
         'With linear damping gamma, the free underdamped oscillation has angular frequency sqrt(omega0^2-gamma^2/4). Eq. 20 alone is no solution for a general forcing term in Eq. 19.'])
def summary(v):
    return dict(lo=min(v),median=median(v),hi=max(v))
def time_paths():
    p=json.loads((HERE/'velocity_plan.json').read_bytes())['sri']
    a=json.loads((HERE/'delay_plan.json').read_bytes())
    v0=1000*p['path_m']/p['t_ms'][0]
    assert abs(v0-p['reported_m_s'][0])<1e-8
    # The monotone extremes here are only a sensitivity analysis. They are not geographic bounds.
    out=[]
    for z in (648,1200):
        for v in (6000,v0):
            t=z/v
            out.append(dict(m=z,assumed_m_s=v,one_way_s=t,two_way_s=2*t,
              attenuation_free_time_fraction_if_entire_axis_is_T=[
                dict(T_s=T,one_way=t/T,two_way=2*t/T) for T in (10,15)]))
    layered={}
    for z in (648,1200):
        ts=[]
        for a1,a2,v1,v2,v3 in product(*a['layer_h_m'],*a['regional_bounds']):
            ts.append(a1/v1+a2/v2+(z-a1-a2)/v3)
        layered[z]=dict(corners=len(ts),one_way_s=[min(ts),max(ts)],two_way_s=[2*min(ts),2*max(ts)])
    return dict(uniform=out,layered=layered,
       basis='19.8 m divided by 6.6 ms is a shallow direct P-wave speed. 6000 m/s is the paper assumption. The other 32 corner choices use delay_plan.json, extending a shallow third layer hypothetically. No deep velocity log or vertical ray is assumed observed.',
       dimensions='P speed in a homogeneous isotropic elastic medium is sqrt((bulk modulus + 4 shear modulus / 3)/density). Density times delay has units kg s/m^3. Medium type may inform a speed prior.',
       axis='Axis fractions assume a direct linear row clock covering the stated dwell. That extra assumption is absent from the two recorded explanations.')
def geometry(path):
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==GEOM
    q=json.loads(raw)
    out=[]
    heights=q["height_over_datum_m"]
    prior=path.with_name("result.json").read_bytes()
    assert hashlib.sha256(prior).hexdigest()=="9098c7a999c7c995b62abab3ddc67a1d4a1e80dec03481e6280bc31868791fc2"
    scores=json.loads(prior)
    assert len(heights)==8 and not scores["passing"] and scores["families"]==288
    assert scores["dates"]==list(q["scenes"])
    for day,d in q['scenes'].items():
        a=d['scale_per_lambda_m']
        # retain the mirrored layout and both assumed surface levels, without moving any of the 8 axes.
        g=[x for h in a for plan in h for x in plan]
        assert len(g)==32 and min(g)>0
        dt=d['centre_seconds_per_Hz']
        for v,f in ((6000,12500),(6000,25000),(3000,12500)):
            lam=v/f
            for z in (648,1200):
                one=z/v
                direct=[z/(lam*x) for x in g]
                from_delay=[one*f/x for x in g]
                two=[(2*one)*f/(2*x) for x in g]
                assert max(abs(p-r) for p,u,w in zip(direct,from_delay,two) for r in (u,w))<1e-10
                periods=[x*lam/dt for x in g]
                check=d['period_m_by_lambda'][d['wavelength_m'].index(lam)]
                assert math.isclose(check,sum(periods)/len(g),rel_tol=5e-13)
                levels={}
                for tag,idx in [('roof_base',0),('roof_local',0),('base_base',1)]:
                    ratio=a[idx][0]
                    hz=[(z+(h if tag=='roof_base' else 0))/(lam*value) for h,value in zip(heights,ratio)]
                    summary_row=dict(Hz=hz,bounds=summary(hz))
                    if z==648:
                        j=scores["dates"].index(day)
                        test,=[r for r in scores["details"] if r["mode"]=="median" and r["gap_Hz"]==88.57 and r["criterion"]=="open" and r["orientation"]==0 and r["projection"]==tag and r["wavelength_m"]==lam]
                        summary_row['previous_shift_test']=dict(zip(scores["columns"],test["dates"][j]))
                    levels[tag]=summary_row
                out.append(dict(day=day,original_orientation_by_datum=levels,m=z,speed_m_s=v,assumed_Hz=f,wavelength_m=lam,
                  seconds_per_Hz=dt,as_in_geometry_py_s=summary(g),one_way_s=one,
                  trace_cycles_per_second=summary(direct),direction='absolute, along the orbit near the aperture midpoint',
                  cycles_in_10_seconds=summary([x*10 for x in direct]),
                  m_per_frequency_bin_by_elapsed_seconds={T:summary([x*lam/T for x in g]) for T in (10,15)},
                  alias_interval_m=summary(periods)))
    assert len(out)==18
    return out
def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--geometry',type=Path,default=HERE.parents[1]/'data/evidence/khafre/geometry.json')
    p.add_argument('--out',type=Path,default=HERE/'acoustic_clock.json')
    a=p.parse_args()
    out=dict(sources=SOURCES,spring=spring(),delay=time_paths(),
      convention=[
       'Diagnostic only. Adopt exp(i K_z z), with K_z=4 pi B/(lambda R sin theta). Eq. 22 also prints 2 pi and t. With physical t the exponent retains time. An undocumented normalization or different coordinate could change the mapping.',
       'One-way tau=z/v in a homogeneous vertical path. Then K_z z = 2 pi [2 B f/(R sin theta)] tau. With two-way delay replace the coefficient in brackets by half. These are equivalent ways to label a single phase if conventions are consistent.',
       'Under the project along-track surrogate, B=0 at mid-aperture and its derivative is projected spacecraft speed U. G=R sin(theta)/(2U) seconds. The midpoint rate in cycles per second is tau f/G. For an ideal Fourier trace of length T, one cycle over T maps to lambda G/T metres. The full T is not tau.',
       'The numbers are predictions for a candidate phase on alternative open scenes. They do not establish a physical coupling or a measured vibration at f. They do not assert the motion was observed. An actual elevation-sensitive baseline can behave very differently.',
       'The pooled rate holds distance fixed over both layouts and both assumed surface levels. For the first layout the three separate rows add roof height only in roof_base. Prior scores are the existing adjusted displacement fits in result.json. They test consistency of shifts with these phase rates. They are not fits to a Doppler centroid.',
       'A single unknown harmonic source also has unknown phase. In x(t)=A cos(2 pi f(t-tau)+phi), changing tau by d and phi by 2 pi f d leaves x unchanged. A known input, multiple coherent frequencies, a shared clock, spatial constraints or a propagation model can supply extra information.',
       'The full phase model is invariant under scaling both speed and depth by the same positive number, or scaling assumed frequency and depth inversely at fixed speed. Independent metrology is necessary for absolute depth.'],
      geometry_sha256=GEOM,comparisons=geometry(a.geometry))
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for k in out['comparisons']:
        if k['m']==648 and k['speed_m_s']==6000:
            print(k['day'],k['assumed_Hz'],round(k['trace_cycles_per_second']['median'],5),
                round(k['m_per_frequency_bin_by_elapsed_seconds'][10]['median'],5))
    print(out['delay']['layered'])
if __name__=='__main__':
    main()
