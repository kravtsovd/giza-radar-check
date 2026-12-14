"""Alternative averaging in the pair test. Uses the same Table 7-8 numbers.
https://www.academia.edu/167376646/Boundary_induced_phase_locking_and_guided_helical_modes_in_SAR_Doppler_tomography_of_the_Giza_Plateau
https://github.com/kravtsovd/giza-radar-check/issues/23#issuecomment-7691490728
This sensitivity check is conditional on common per-depth weights.
"""
import argparse,itertools,json,math
from pathlib import Path
from pillar_pairs import TABLES,match,err,IDS,SOURCE,PLAN

def bounds(t,eps,sd_extra):
    # the complex covariance disk also covers arbitrary dependence between traces.
    m=t['mean']
    s=[x+sd_extra for x in t['sd']]
    R=[math.exp(-x*x/2)for x in s]
    pairs={}
    for i,j in itertools.combinations(IDS,2):
        a,b=R[i],R[j]
        r=math.sqrt((1-a*a)*(1-b*b))
        z=a*b
        assert r<z
        shift=math.asin(r/z)
        pairs[i,j]=dict(worst_case_angle_change=shift,least_pair_length=z-r,
                independent_pair_length=z,
                error_bound=max(0,err(m[i],m[j])-shift-2*eps))
    loose=[max(pairs[p]['error_bound']for p in g)for g in match(IDS)]
    return dict(allowance_mean=eps,allowance_sd=sd_extra,
        max_angle_slack=max(p['worst_case_angle_change']for p in pairs.values()),
        least_independent_length=min(p['independent_pair_length']for p in pairs.values()),
        worst_case_minimum_length=min(p['least_pair_length']for p in pairs.values()),
        lower_bound_best_worst_error=min(loose),per_edge={f'{i+1}-{j+1}':p for (i,j),p in pairs.items()})

def results():
    return dict(source=SOURCE,plan=PLAN,
        question='If one changes the order in section 6.5.3 and averages phase differences first, how close could the four pairs get to opposition?',
        assumption='The centers are circular means and the dispersions are conventional circular SD of individual unit phases with the same weights and support for both members and the pair. We do not know the actual definition, weights, symbols or masks. A new support, estimator or other file is a new test.',
        derivation='For unit complex phases U and V, E(U conjugate(V)) is in a disk around E(U) conjugate(E(V)) with radius sqrt((1-Ru^2)(1-Rv^2)) by Cauchy-Schwarz. Its largest change in angle is bounded by arcsin(radius/(Ru Rv)). Triangle inequality gives the lower bound for each edge. Minimize the maximum of those lower bounds over all 105 matchings. It need not be attainable.',
        results={d:[bounds(t,0,0),bounds(t,.005,.005)]for d,t in TABLES.items()})

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    out=json.dumps(results(),allow_nan=False,indent=1)+'\n'
    if args.out:args.out.write_text(out)
    else:print(out,end='')

