"""Contrast three uses of a number in the public talks. See frequency_sources.json.
Source text https://www.mdpi.com/2072-4292/14/20/5231 and https://arxiv.org/html/2208.00811.
"""
# Do not transfer an acoustic frequency across stages without a verified map.
from pathlib import Path
from fractions import Fraction
import math,json


def nearest(f,b):
    n=round(Fraction(f)/b)
    candidate=n*b
    return dict(index=n,value=float(candidate),error_hz=float(candidate-f),
                error_percent=float(100*(candidate-f)/f),is_exact=bool(f==candidate),
                worst_possible_distance_hz=float(b/2))


def compute():
    b=Fraction(108,25)
    pairs={f:{str(float(k)):nearest(f,k) for k in (b,100*b)} for f in (12500,25000)}
    for r in pairs.values():
        assert all(not v['is_exact'] for v in r.values())
    a=math.pi**2/4.32
    vals=dict(montenero=dict(displayed_m=[2.278,2.285],calculated=a,diff_mm=(a-2.278)*1000,
               if_432_m=math.pi**2/432,said_mm=3),
               frequencies=[dict(hz=float(f),model_lambda_m=float(6000/f),
                      lengths_in_648_m=float(648*f/6000)) for f in (b,100*b,Fraction(12500),Fraction(25000))],
               speed_m_s=6000,multiples=pairs,
               scope='The printed equation fixes the interpretation of the Italian number in the Montenero slide. The interview is a contextual reading. No propagation speed, frequency or scale is measured here. The assumed speed and the 648 m illustration belong to different claims.',
               grid='A multiple of 4.32 is always within 2.16 Hz of any target in this range. A match at that accuracy cannot select a harmonic.')
    return vals


if __name__=='__main__':print(json.dumps(compute(),indent=1))

