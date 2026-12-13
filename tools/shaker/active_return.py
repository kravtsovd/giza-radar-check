"""Conditional bounds for a single flat, nonresonant return from heating or pressure.
This is not a model of passive sensing, and not a specification of a Giza acquisition.
ITU-R RS.2105-3, Table 13, example SAR-F6. Elastic and optical references are in SOURCES.
"""
import argparse
import json
import math
from pathlib import Path

SOURCES={
    "itu": "https://www.itu.int/dms_pubrec/itu-r/rec/rs/R-REC-RS.2105-3-202506-I%21%21PDF-E.pdf#page=26",
    "elastic": "https://doi.org/10.1103/PhysRevB.34.4129",
    "elastic_review": "https://journals.iucr.org/s/issues/2005/02/00/xj5005/index.html",
    "radiation_pressure": "https://www.ocw.mit.edu/courses/6-013-electromagnetics-and-applications-spring-2009/MIT6_013S09_lec14.pdf#page=4",
    "coherent": "https://doi.org/10.1103/RevModPhys.84.621",
    "equal_priors": "https://stax.strath.ac.uk/downloads/5138jf61t?locale=en#page=67",
    "ambient": "https://www.youtube.com/watch?v=fszqQaODIcs&t=1456s",
    "combined": "https://www.youtube.com/watch?v=bM8vzUUZdVM&t=6006s",
    "phonons": "https://www.youtube.com/watch?v=UrC0mrWFVo4&t=5398s",
    "motion": "https://www.youtube.com/watch?v=9V5y8-mlGos&t=4380s",
    "overlap": "https://www.ifi.unicamp.br/~cabrera/teaching/aula%2016%202011s1.pdf#page=7",
    "dolinar": "https://dspace.mit.edu/bitstream/handle/1721.1/56414/RLE_QPR_111_VII.pdf#page=3"
}
C=299792458.
H=6.62607015e-34
F0=9.8e9
BW=1.2e9
FMIN,FMAX=F0-BW/2,F0+BW/2
HEIGHT=514000.
POWER=7000.
GAIN=10**(47./10)
PRF=6000.
PERIOD=1/PRF
PULSE=50.e-6
DUTY=PULSE*PRF
SEC=60.
FLUX=POWER*GAIN/(4*math.pi*HEIGHT**2)
AVG=FLUX*DUTY
OMEGA=2*math.pi*PRF
FIRST=2*FLUX*math.sin(math.pi*DUTY)/math.pi
C_P=1.e6
NU=.30
ALPHA=2.e-5
G=ALPHA*(1+NU)/(1-NU)/C_P
V=4000.
Z=2500.*V
PHOTONS=POWER*DUTY*SEC/(H*FMIN)
SLOPE=4*math.pi*FMAX/C
DEPTH=648.


def readout(m):
    # one bounded phase change between common passive maps, even allowing every transmitted photon at the detector.
    phi=SLOPE*m
    b=PHOTONS*phi**2
    adv=.5*math.sqrt(-math.expm1(-b))
    return dict(peak_m=m,max_phase_rad=phi,max_squared_separation=b,
                max_success_equal_prior=.5+adv,max_advantage=adv)


def profile(L):
    # the integral of the survival function of the absorption profile equals its first moment.
    t=L/V
    a=PULSE/2
    first=2*G*FIRST*t/(1+(OMEGA*t)**2)
    direct=G*FIRST/(OMEGA*math.hypot(1,OMEGA*t))
    factor=-math.expm1(-a/t)
    tail=math.exp(-(PERIOD-a)/t)*math.expm1(-2*a/t)/math.expm1(-PERIOD/t)
    peak=2*G*FLUX*t
    once=peak*factor
    periodic=peak*(factor+tail)
    assert 0<once<=periodic<=peak*(1+1.e-12)
    assert first<=G*FIRST/OMEGA*(1+1.e-12)
    # The exponential extending beyond the reflector is an envelope for its top-side contribution only.
    return dict(mean_or_scale_m=L,all_profiles_first_echo=readout(peak),
         exponential_one_pulse=readout(once),exponential_train=readout(periodic),
         exponential_first_harmonic=readout(first),direct_harmonic_m=direct)


def horizon(target):
    assert .5<target<1.
    u=math.sqrt(-math.log1p(-(2*target-1)**2)/PHOTONS)/SLOPE
    return dict(target_correct=target,necessary_peak_m=u,
        necessary_mean_absorption_m=u*V/(2*G*FLUX),target_gain_over_1cm=u*V/(2*G*FLUX*.01))


def depth_pair(step):
    # even disjoint windows have unique strips of length at most the shift. Use nonnegativity before subtracting their integrals.
    delay=2*step/V
    periods=delay*PRF
    whole=int(math.floor(periods))
    frac=periods-whole
    dose=FLUX*PERIOD*(whole*DUTY+min(frac,DUTY))
    peak=G*dose
    match=math.isclose(periods,round(periods),abs_tol=1e-12,rel_tol=0.)
    return dict(first_depth_m=DEPTH,other_depth_m=DEPTH+step,
        lag_s=delay,periods=periods,one_edge_J_m2=dose,
        any_fixed_profile=readout(peak),
        with_first_moment_at_most_1cm=readout(min(peak,2*G*FLUX*.01/V)),
        steady_train_identical=match)


def periodic_ac():
    # A primitive of a mean-zero periodic drive has oscillation no greater than its positive part over one period.
    excursion=FLUX*PERIOD*DUTY*(1-DUTY)
    return dict(dose_excursion_J_m2=excursion,
         any_fixed_profile=readout(G*excursion),first_moment_1cm=readout(min(G*excursion,2*G*FLUX*.01/V*max(DUTY,1-DUTY))),
         measured_against='zero AC with the same mean, after the turn-on transient. Covers every harmonic together.')


def result():
    assert abs(POWER*DUTY-2100.)<1.e-8
    thermal=G*FLUX*PULSE
    radiation_tone=4*FIRST/(C*Z*OMEGA)
    perfect_flux=2*math.sqrt(2*AVG/2.e6)/OMEGA
    samples=[profile(L) for L in [.001,.01,.03,.1,V/OMEGA,.3,1.,3.,10.]]
    return dict(sources=SOURCES,
      limits=['Example SAR-F6. No measured power or absorption at Giza is assumed.',
        'Linear homogeneous plane strain at normal incidence. Fixed positive deposited heat profile in the overburden. Its integral is at most one. No diffusion, resonance, focusing, material change or later returns.',
        'Compare the same known background with vs without one additional displacement echo, for equal prior odds. This excludes passive signals, separate emitters and altered scattering strength.',
        'Depth pair calculation only changes the return delay. Both cases share a real constant reflection coefficient with absolute value at most one, speed, gain, and an absorption profile supported entirely above both boundaries. The finite pulse train has the stated shape.',
        'One small round-trip phase modulation per incident mode between common passive linear maps. Each phase is bounded by the stated slope times displacement. Coherent probe. No feedback or multiple passes.',
        'Apply the complete 60 s transmitted energy as if all photons could probe the full signal. For a generous envelope use the low band edge for photon count and the high edge for phase. Assumed band is strictly limited.',
        'Single-tone results apply to the steady periodic response. All-profile first-echo bound covers the pulse train, its onset and all its harmonics, including the common time shift. Exponential harmonic uses the optically thick limit.',
        'The thermal and ideal mirror cases are separate. Direct static heating is common to both hypotheses. The pressure displacement integral neglects restoring forces.'],
      radar=dict(height_m=HEIGHT,peak_W=POWER,gain_dBi=47,center_Hz=F0,bandwidth_Hz=BW,PRF_Hz=PRF,
              pulse_s=PULSE,average_W=POWER*DUTY,assumed_dwell_s=SEC,peak_W_m2=FLUX,
              mean_W_m2=AVG,first_harmonic_W_m2=FIRST,pulse_J_m2=FLUX*PULSE,total_J_m2=AVG*SEC),
      material=dict(assumed_alpha_per_K=ALPHA,assumed_poisson=NU,
              heat_capacity_J_m3_K=C_P,gain_m_per_J_m2=G,assumed_speed_m_s=V,acoustic_Z=Z),
      ideal_readout=dict(max_N=PHOTONS,max_phase_slope_rad_m=SLOPE,
                needed=[horizon(p) for p in [.55,.75,.9,.95]]),
      depth_comparison=[depth_pair(s) for s in [.1,.5,1.,2.,3.,5.,10.,20.,50.]],
      thermal=dict(periodic_ac=periodic_ac(),isolated_direct_m=thermal,sixty_second_direct_m=G*AVG*SEC,scenarios=samples,
              max_first_harmonic_exponential=readout(G*FIRST/OMEGA),optimal_scale_m=V/OMEGA,
              max_first_harmonic_any_profile=readout(2*G*FIRST/OMEGA)),
      pressure=dict(mirror_peak_Pa=2*FLUX/C,first_echo_tone=readout(radiation_tone),
              first_echo_full_integrated_60s=readout(4*AVG*SEC/(C*Z))),
      control=dict(perfect_conversion_nonstoring_m=perfect_flux,assumed_impedance=2.e6,
              resonant_lossless_energy_only_m=math.sqrt(2*AVG*SEC/1000)/OMEGA,
              total_mode_mass_kg=1000,capture_m2=1.,
              note='Total energy alone permits a much larger response with a different coupling mechanism.'),
      time=dict(sample_depth_m=DEPTH,roundtrip_s=2*DEPTH/V,roundtrip_pulses=2*DEPTH/V*PRF,
         unmarked_periodic_depth_interval_m=V/(2*PRF)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    name=parser.parse_args().out
    name.write_text(json.dumps(result(),indent=2,allow_nan=False)+'\n')

