"""Invert the top-layer travel time in sweep_design.json, point by point."""
import numpy as np

def inverse(q, h=2., alpha=3124 / 1426):
    q=np.asarray(q, dtype=float)
    if not np.isfinite(q).all() or (q<0).any() or h<0 or alpha<=0:
        raise ValueError('Nonnegative finite equivalent depths, positive velocity ratio required.')
    return np.where(q<=h*alpha,q/alpha,q-h*(alpha-1.))

if __name__ == '__main__':
    from focus import equivalent
    for h in (0.,1.,2.,30.):
        z=np.r_[np.arange(0,150,.05),h,h+1.e-6,max(0,h-1.e-6)]
        np.testing.assert_allclose(inverse(equivalent(z,h),h),z,rtol=1.e-13,atol=1.e-13)
    print('Layer inverse OK, including the shallow branch.')
