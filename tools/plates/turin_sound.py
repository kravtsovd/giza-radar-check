"""Recalculate the projected acoustic examples. No fitted shift or measured SAR datum.

See https://www.youtube.com/watch?v=fVsOidEbDYI&t=438s for the well,
https://www.youtube.com/watch?v=fVsOidEbDYI&t=443s for the beam and
https://www.youtube.com/watch?v=fVsOidEbDYI&t=611s for the corridor.
The alternatives only illustrate boundary conditions and model sensitivity.
"""
from math import cos, cosh, pi, sqrt, tan
from pathlib import Path
import argparse, json

SAVE=Path(__file__).with_suffix('.json')
SOURCE='https://www.youtube.com/watch?v=fVsOidEbDYI&t='
C=343.


def bracket(func,left,right):
    if not func(left)<0<func(right):
        raise ValueError('bracket')
    for _ in range(63):
        x=(left+right)/2
        if func(x)<0:left=x
        else:right=x
    return (left+right)/2


def neck(a,v,l):
    return C/(2*pi)*sqrt(a/(v*l))


def well():
    area=pi*.825**2
    return dict(at_s=[438,443,450],radius_m=.825,depth_m=4.,cylinder_m3=4*area,
        slide_volume_m3=8.56,effective_neck_m=3.15,opening_m2=1.35,
        Helmholtz_Hz=neck(1.35,8.56,3.15),
        air_column=[dict(height_m=h,odd_quarter_waves_Hz=[j*C/(4*h) for j in (1,3,5)],
                    Helmholtz_changing_air_volume_Hz=neck(1.35,h*area,3.15))
                    for h in (4.,3.5,3.,2.75,2.5,2.,1.5,1.)])


def wall():
    # distinguish the number as printed, the first clamped-free root and changes in the model.
    length,b,h,modulus,density=4.18,.90,1.8,45e9,2600.
    root=bracket(lambda t:-cos(t)*cosh(t)-1,1.57,2.)
    area=b*h
    def hz(width,thickness,span):
        return root**2/(2*pi)*sqrt(modulus*width*thickness**3/(12*density*area*span**4))
    full=hz(b,h,length)
    return dict(at_s=443,length_m=length,b_m=b,h_m=h,modulus_Pa=modulus,density_kg_m3=density,
        area_m2=area,inertia_m4=b*h**3/12,slide_Hz=17.5,
        printed_substitution_Hz=.559*sqrt(45e9*.437/(2600*1.62*4.18**4)),first_root=root,
        exact_Hz=full,swap_axes_Hz=hz(h,b,length),double_length_Hz=hz(b,h,2*length),
        implied_length_m=length*sqrt(full/17.5),implied_modulus_Pa=modulus*(17.5/full)**2)


def corridor():
    # Open mouth p(0)=0. With pressure p(x) proportional to sin(k*x), the
    # speed is set by cos(k*x). At L the uniform cavity has compliance
    # V/(rho*c^2). Matching volume flux gives (kL)*tan(kL)=A*L/V.
    l,a,v=21.,2.,8.2
    h=neck(a,v,l)
    q=bracket(lambda t:t*tan(t)-l*a/v,0.,pi/2-1e-8)
    if abs(q*tan(q)-l*a/v)>1e-12:
        raise ValueError('duct root')
    return dict(at_s=[611,616,625,631],volume_m3=v,length_m=l,opening_m2=a,
        uniform_plug_Hz=h,kL_in_plug_model=2*pi*h*l/C,first_solution_kL=q,
        ideal_open_duct_with_uniform_cavity_Hz=q*C/(2*pi*l),
        rigid_end_odd_modes_Hz=[j*C/(4*l) for j in range(1,18,2)])


def calculate():
    return dict(frames=[SOURCE+str(t)+'s' for t in (438,443,450,611,616,625,631)],
        references=['https://phys.unsw.edu.au/jw/Helmholtz.html',
        'https://student.utrgv.edu/miguel.martinez09/TransverseVibration.pdf'],
        air_speed_m_s=C,Predio_Canopoli=well(),lateral_wall=wall(),Egyptian_illustration=corridor(),
        limits=['The first two models refer to Predio Canopoli in Sardinia.',
                'The separate Egyptian corridor is an illustration. The acoustic path and geometry are assumed.',
                'The ideal duct ignores loss, radiative end correction and variation in cross section.',
                'A calculated resonance is neither a field spectrum nor a depth calibration.'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    z=calculate()
    if a.check:
        original=json.loads(SAVE.read_text())
        def compare(x,y):
            if isinstance(x,dict):return x.keys()==y.keys() and all(compare(x[k],y[k]) for k in x)
            if isinstance(x,list):return len(x)==len(y) and all(compare(q,r) for q,r in zip(x,y))
            if isinstance(x,float):return abs(x-y)<=1e-11*max(1.,abs(y))
            return x==y
        if not compare(z,original):raise ValueError('changed result')
    else:SAVE.write_text(json.dumps(z,indent=2,allow_nan=False)+'\n')
    print(z['lateral_wall']['printed_substitution_Hz'],z['Egyptian_illustration']['ideal_open_duct_with_uniform_cavity_Hz'])

