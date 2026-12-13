"""Independent arithmetic and discrete first-return checks for active_return.py.
https://doi.org/10.1103/PhysRevB.34.4129
https://doi.org/10.1103/RevModPhys.84.621
"""
from pathlib import Path
from math import isclose,ceil,sqrt,pi
import json
import numpy as np


def require(a,b,rtol=2e-12):
    assert isclose(a,b,rel_tol=rtol,abs_tol=1.e-32),(a,b)


def check(path):
    x=json.loads(path.read_bytes())
    r=x['radar']
    mat=x['material']
    power=r['peak_W']*10**(r['gain_dBi']/10.)
    s=power/(4*pi*r['height_m']**2)
    require(s,r['peak_W_m2'])
    c=299792458.
    n=2100*60/(6.62607015e-34*9.2e9)
    require(n,x['ideal_readout']['max_N'])
    g=(1.3/.7)*20.e-6/1.e6
    require(g,mat['gain_m_per_J_m2'])
    full=g*s*50.e-6
    require(full,x['thermal']['isolated_direct_m'])
    require(g*s*.7/20000,x['thermal']['periodic_ac']['any_fixed_profile']['peak_m'])
    for item in x['thermal']['scenarios']:
        require(item['all_profiles_first_echo']['peak_m'],2*g*s*item['mean_or_scale_m']/4000)
    line=x['depth_comparison']
    require(line[2]['any_fixed_profile']['peak_m'],3*full)
    assert line[2]['steady_train_identical']
    # full rectangular pulses, including the two transients, evaluated as differences of cumulative energy.
    dt=1./(6000*100)
    train=np.r_[np.zeros(6401),np.tile(np.r_[np.ones(30),np.zeros(70)],500),np.zeros(6401)]
    charge=np.r_[0.,np.cumsum(train)]*dt*s
    grid=np.arange(len(charge))
    def integ(L,R):
        return charge[R.clip(0,len(train))]-charge[L.clip(0,len(train))]
    z_ticks=np.array([1,4,15,30,35,50,79,120,270,360,1100,2251])
    trials=0
    sharp=0.
    ac=0.
    for i in z_ticks:
        response=g*integ(grid-i,grid+i)
        assert response.max()<=2*g*s*i*dt*(1+1.e-8)
        center=response[9401:49401]
        var=center-center.mean()
        rr=abs(var).max()/x['thermal']['periodic_ac']['any_fixed_profile']['peak_m']
        ac=max(ac,float(rr))
        assert rr<=1.+1.e-8
        for row in line:
            off=int(round(row['lag_s']/dt))
            require(off*dt,row['lag_s'])
            other=g*integ(grid-i-off,grid+i-off)
            ratio=abs(response-other).max()/row['any_fixed_profile']['peak_m']
            assert ratio<=1.+1.e-8
            sharp=max(sharp,float(ratio))
            if row['steady_train_identical']:
                assert np.max(abs(response-other)[40000:49000])<2.e-29
            trials+=1
    require(sharp,1.,1.e-8)
    require(ac,1.,1.e-8)
    # Compare independent arbitrary precision exponential, using the bound on the phase norm.
    import decimal as dec
    dec.getcontext().prec=50
    D=dec.Decimal
    separation=D(str(n))*(D(str(4*pi*10.4e9/c))*D(str(3*full)))**2
    prob=(D(1)+(D(1)-(-separation).exp()).sqrt())/D(2)
    require(float(prob),line[2]['any_fixed_profile']['max_success_equal_prior'])
    print('checked',trials,'depth differences,',len(z_ticks),'AC bounds. Equal-prior ceiling at one meter',round(float(prob),9))


if __name__=='__main__':
    check(Path(__file__).resolve().parents[1]/'data/evidence/shaker/active_return.json')

