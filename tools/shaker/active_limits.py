"""Sensitivity of the explicit first-return model to radar and velocity.
ITU-R RS.2105-3, 7.7 Table 13, seven SAR examples. Sensor numbers need not describe the Giza scenes.
https://www.itu.int/dms_pubrec/itu-r/rec/rs/R-REC-RS.2105-3-202506-I%21%21PDF-E.pdf#page=26
https://github.com/kravtsovd/giza-radar-check/issues/21
"""
from active_return import G,H,FMIN,FMAX,C,SEC,SOURCES,depth_pair
import argparse
import json
import math
from pathlib import Path

# height in km, transmit gain dBi, peak and average watts. Use the lowest F7 height and 15% duty limit.
SYSTEMS=[(514,45.5,2000,400),(620,45.5,7600,836),(512,46,3000,270),(620,46.8,7600,836),
         (514,43.4,2260,452),(514,47,7000,2100),(650,45.6,1800,270)]
TABLE='6873d47656bb12de031678101feabc56faf53d030c9fed1779499cbc49581b04'
SPEED=[3000,3221,3500,4000,4359,5000,5491,6000]


def solve(h,g,p,m):
    s=p*10**(g/10)/(4*math.pi*(1000*h)**2)
    n=m*SEC/(H*FMIN)
    k=4*math.pi*FMAX/C
    def ceiling(u):
        return .5+.5*math.sqrt(-math.expm1(-n*(k*u)**2))
    def arbitrary(v,moment):
        # use the peak flux for both changed edges. Nonnegative energy lets us bound the difference by just one edge.
        return ceiling(2*G*s*moment/v)
    sample={str(v):dict(one_m=arbitrary(v,1.),mean_one_cm=arbitrary(v,.01),
                   one_m_gain_for_95_percent=math.sqrt(-math.log(1-.9**2)/n)/k/(2*G*s/v)) for v in SPEED}
    return dict(scenario=[h,g,p,m],peak_W_m2=s,math_upper_N=n,assuming=sample)


def train(v):
    d=2/v
    t=1/6000.
    w=50.e-6
    n,rem=divmod(d,t)
    span=n*w+min(rem,w)
    if abs(v-4000)<1.e-9:assert abs(span-3*w)<1.e-15
    s=SYSTEMS[5]
    peak=s[2]*10**(s[1]/10)/(4*math.pi*(s[0]*1.e3)**2)
    u=G*peak*span
    a=(4*math.pi*FMAX/C)*u
    b=a*a*s[3]*SEC/(H*FMIN)
    return dict(speed_m_s=v,shift_s=d,periods=d/t,illumination_s=span,peak_m=u,
                max_equal_prior=.5+.5*math.sqrt(-math.expm1(-b)))


def run():
    by={f'SAR-F{j+1}':solve(*row) for j,row in enumerate(SYSTEMS)}
    worst=max(by,key=lambda key:by[key]['assuming']['3000']['one_m'])
    assert worst=='SAR-F6'
    grid=[train(v) for v in range(3000,6001)]
    peak=max(grid,key=lambda y:y['max_equal_prior'])
    assert abs(grid[1000]['max_equal_prior']-depth_pair(1.)['any_fixed_profile']['max_success_equal_prior'])<1.e-12
    for a,b in zip(grid,grid[1:]):assert a['peak_m']+1.e-30>=b['peak_m']
    return dict(source=SOURCES['itu'],sha256=TABLE,rows=by,maximum=worst,
        notes=['Sensitivity bracket from 3000 to 6000 m/s. This is a range of assumptions, not a measurement.',
               'All seven examples use the full 9.2 to 10.4 GHz envelope with 60 seconds at nominal average power. Treat F7 average as peak times the duty limit.',
               'The general upper values allow any nonnegative power history within the peak cap and total energy cap. For the one-meter step with no profile scale limit the bound decreases as speed rises. For the same heating profile with first moment at most 1 cm use the smaller bound.',
               'Replace the effective moment by the distance step only when comparing two depths at identical heating, common real coefficient and support above both. This is not an absolute displacement bound for arbitrary absorption.',
               'The pulse-specific answer is a separate calculation. For fixed rectangular pulses, the maximum dose interval is nondecreasing in its length, including between the checked integer velocities.'],
         scenario_fields=['height_km','gain_dBi','peak_W','average_or_upper_W'],
         fixed_train=dict(speeds=len(grid),max_case=peak,cases=[train(v) for v in SPEED]))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    result=run()
    p.parse_args().out.write_text(json.dumps(result,indent=2)+'\n')

