"""Angular phase checks on the readable model, not on radar acquisitions.
https://www.academia.edu/167376646/Boundary_induced_phase_locking_and_guided_helical_modes_in_SAR_Doppler_tomography_of_the_Giza_Plateau
Sections 6, 8 and 9. Readable text only. Equations 20, 26, 28, 29 and Appendix C.
https://github.com/kravtsovd/giza-radar-check/issues/23
"""
import cmath,itertools,json,math
from pathlib import Path
import argparse

def results():
    # the factor at a half turn is independent of depth, time, radial envelope and initial orientation.
    m=8
    rows=[]
    for mode in range(m):
        values=[cmath.exp(2j*math.pi*k*mode/m) for k in range(m)]
        half_ratio=(-1)**mode
        assert all(abs(values[k+4]-values[k]*half_ratio)<1.e-13 for k in range(4))
        splits=[]
        for tail in itertools.combinations(range(1,8),3):
            A=(0,)+tail
            B=tuple(i for i in range(8)if i not in A)
            a=sum(values[i]for i in A)/4
            b=sum(values[i]for i in B)/4
            assert abs(a+b-sum(values)/4)<1.e-13
            nonzero=min(abs(a),abs(b))>1.e-13
            if mode and nonzero:assert abs(a/b+1)<1.e-11
            splits.append((A,abs(a),abs(b),bool(nonzero and abs(a/b+1)<1.e-11)))
        assert len(splits)==35
        best=max(min(a,b)for _,a,b,_ in splits)
        pred=1. if mode in (0,4) else (math.sqrt(.5)if mode%2==0 else 1/(4*math.sin(math.pi/8)))
        assert abs(best-pred)<1.e-13
        where=[list(q)for q,a,b,_ in splits if min(a,b)>=best-1e-12]
        rows.append(dict(mode_mod_8=mode,half_turn=half_ratio,quarter_turn=[round(math.cos(mode*math.pi/2)),round(math.sin(mode*math.pi/2))],
             partitions=len(splits),defined_opposing_group_means=sum(x[3]for x in splits),
             best_min_group_coherence=pred,maximizers=where,
             both_at_least_08_and_half_turn_minus=bool(pred>=.8 and half_ratio==-1)))
    assert not any(x['both_at_least_08_and_half_turn_minus']for x in rows)
    return dict(source='https://www.academia.edu/167376646/Boundary_induced_phase_locking_and_guided_helical_modes_in_SAR_Doppler_tomography_of_the_Giza_Plateau',
       scope='Equations 26 and 28 give the exact sign for any half turn. Enumeration additionally assumes eight equal angular steps at a common radius and depth, and four per group. It does not assume the table used those angles.',
       limit='Cases with a null group mean have no defined group phase. Group averages over runs need not represent one reconstruction. Other angular spacings, mixed modes, different subsystems or a changed observation law require separate tests.',
       sign='Every linear combination of even angular orders is unchanged under a half turn. Two opposite traveling orders plus and minus 2 share this property.',
       identity='For two equal groups their vector means sum to twice the overall vector mean. If the latter is zero the means have equal magnitude and are opposite or both vanish.',
       best_min_coherence_for_single_odd_order_on_uniform_octagon=1/(4*math.sin(math.pi/8)),
       rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    s=json.dumps(results(),indent=2,allow_nan=False)+'\n'
    if a.out:a.out.write_text(s)
    else:print(s,end='')

