"""Audit Tables 5-8 against sections 6.5, 7.4 and 10.2.3.
https://www.academia.edu/167376646/Boundary_induced_phase_locking_and_guided_helical_modes_in_SAR_Doppler_tomography_of_the_Giza_Plateau
https://github.com/kravtsovd/giza-radar-check/issues/23#issuecomment-7691490728
Inputs are transcriptions from the accessible article text. No radar data.
"""
import argparse,cmath,itertools,json,math
from pathlib import Path

SOURCE="https://www.academia.edu/167376646/Boundary_induced_phase_locking_and_guided_helical_modes_in_SAR_Doppler_tomography_of_the_Giza_Plateau"
PLAN="https://github.com/kravtsovd/giza-radar-check/issues/23#issuecomment-7691490728"
TABLES={
 '4a':dict(x=[-441,-338,-218,-95,133,232,304,463],sx=[26,28,32,38,25,22,26,29],
           mean=[-1.53,-1.52,-1.49,1.50,1.51,1.53,1.48,-1.54],
           sd=[.17,.16,.18,.18,.17,.17,.18,.16]),
 '4b':dict(x=[-237,-159,-115,-53,41,87,144,256],sx=[9,16,11,12,11,9,9,14],
           mean=[-1.56,-1.55,-1.52,1.54,1.53,1.55,1.50,-1.57],
           sd=[.15,.15,.16,.17,.16,.16,.17,.15])}
TARGET=.1
PRINT=.005
N=8
IDS=tuple(range(N))
MIRROR=tuple((i,7-i) for i in range(4))
HALF=tuple((i,4+i) for i in range(4))

def match(rest):
    # pairing the least remaining label avoids counting permutations of a pairing.
    if not rest:
        yield ()
        return
    for k,j in enumerate(rest[1:],1):
        for tail in match(rest[1:k]+rest[k+1:]):
            yield ((rest[0],j),)+tail

def err(a,b):
    d=abs(math.remainder(a-b,2*math.pi))
    z=abs(cmath.phase(-cmath.exp(1j*a)/cmath.exp(1j*b)))
    assert abs(z-(math.pi-d))<1e-12
    return math.pi-d

def check(pairs,t):
    m,s,x=(t[k] for k in ('mean','sd','x'))
    e=[err(m[i],m[j]) for i,j in pairs]
    mid=[.5*(x[i]+x[j]) for i,j in pairs]
    # If the reported spread is circular SD, R = exp(-s²/2).  Under independence multiply the two R values.
    prod=[math.exp(-.5*(s[i]**2+s[j]**2)) for i,j in pairs]
    return dict(delta_from_pi_rad=e,worst=max(e),mean=sum(e)/4,
                best_worst_after_rounding=max(0,max(e)-2*PRINT),
                minimum_allowance_per_center=max(0,(max(e)-TARGET)/2),
                midpoints_px=mid,minimum_worst_midpoint_distance_px=(max(mid)-min(mid))/2,
                independent_marginals_circular_SD_difference_R=prod)

def summarize(rows):
    best=min(v['worst'] for v in rows)
    cert=[j for j,v in enumerate(rows) if v['worst']<=best+1e-12]
    return dict(total=len(rows),best_worst_rad=best,best_pairing_indices=cert,
                minimum_per_mean_change_for_01=max(0,(best-TARGET)/2),
                extra_per_mean_beyond_rounding_for_01=max(0,(best-TARGET)/2-PRINT),
                best_worst_if_rounded_rad=max(0,best-2*PRINT),
                least_average_rad=min(v['mean'] for v in rows),
                at_most_01=sum(v['worst']<=TARGET for v in rows),
                at_most_01_if_rounded=sum(v['worst']<=TARGET+2*PRINT for v in rows),
                at_most_005_if_rounded=sum(v['worst']<=.05+2*PRINT for v in rows),
                at_most_01_indices=[j for j,v in enumerate(rows) if v['worst']<=TARGET])
def affine(wx,wy):
    # exact slope interval from all pairwise intercept bounds for errors in BOTH coordinates.
    x,y=TABLES['4a']['x'],TABLES['4b']['x']
    def interval(t):
        lo,hi=0,math.inf
        for i,j in itertools.combinations(IDS,2):
            dy,dx=y[j]-y[i],x[j]-x[i]
            ey,ex=t*(wy[j]+wy[i]),t*(wx[j]+wx[i])
            lo=max(lo,(dy-ey)/(dx+ex))
            if dx>ex:hi=min(hi,(dy+ey)/(dx-ex))
        return lo,hi
    low,high=0.,256.
    for _ in range(64):
        t=(low+high)/2
        v,w=interval(t)
        if v>w:low=t
        else:high=t
    lo,hi=interval(high)
    a=(lo+hi)/2
    b=max(yi-a*xi-high*(vi+a*ui) for yi,xi,vi,ui in zip(y,x,wy,wx))
    residual=[yi-a*xi-b for xi,yi in zip(x,y)]
    scaled=[r/(v+a*u) for r,u,v in zip(residual,wx,wy)]
    assert abs(max(map(abs,scaled))-high)<1.e-10
    return dict(common_factor=high,scale=a,shift=b,residual_4b_px=residual,scaled=scaled,
                feasible_scale_if_factor_one=list(interval(1)) if interval(1)[0]<=interval(1)[1] else None)

def results():
    pairs=list(match(IDS))
    assert len(pairs)==len(set(pairs))==105 and all(sorted(sum(p,()))==list(IDS) for p in pairs)
    full=[]
    for k,p in enumerate(pairs):
        r={d:check(p,t) for d,t in TABLES.items()}
        full.append(dict(id=k,pairs=[[i+1,j+1]for i,j in p],**r))
    summary={d:summarize([v[d] for v in full]) for d in TABLES}
    summary['common']=summarize([dict(worst=max(r['4a']['worst'],r['4b']['worst']),
                               mean=(r['4a']['mean']+r['4b']['mean'])/2) for r in full])
    cross={}
    for d,t in TABLES.items():
        m=t['mean']
        # Sorted opposite signs, smallest absolute negative paired with largest positive.
        p=sorted((i for i in IDS if m[i]>0),key=lambda i:m[i])
        q=sorted((i for i in IDS if m[i]<0),key=lambda i:m[i])
        assert len(p)==len(q)==4 and max(m)-min(m)<math.pi
        val=max(math.pi-m[i]+m[j] for i,j in zip(p,q))
        assert abs(val-summary[d]['best_worst_rad'])<1e-12
        lower=math.pi-sum(map(abs,m))/4
        assert abs(lower-summary[d]['least_average_rad'])<1e-12
        u=[cmath.exp(1j*a) for a in m]
        cp,cq=[sum(u[i]for i in g)/4 for g in (p,q)]
        e=[err(a,b)for a,b in itertools.combinations(m,2)]
        cross[d]=dict(minimax_independent_check=val,average_lower_bound=lower,all_edges=len(e),
             passing_edges=sum(v<=TARGET for v in e),passing_edges_if_rounded=sum(v<=TARGET+2*PRINT for v in e),
             nearest_for_each=[min(err(m[i],m[j])for j in IDS if i!=j) for i in IDS],
             positive_labels=[i+1 for i in sorted(p)],negative_labels=[i+1 for i in sorted(q)],
             positive_negative_lengths=[abs(cp),abs(cq)],difference_of_sign_group_means=abs(cmath.phase(cp/cq)),
             maximum_change_if_rounded=PRINT,least_difference_R_if_linear_rms_centered=(1-.5*max(t['sd'])**2)**2)
    a,b=TABLES.values()
    fits=dict(exact_4a_free_4b=affine([0]*N,[1]*N),both_pixels=affine([1]*N,[1]*N),
              both_reported_spreads=affine(a['sx'],b['sx']))
    return dict(source=SOURCE,plan=PLAN,tables=TABLES,
        rule='The approximate centers in Tables 7-8 are tested as the same estimates used in section 6.5.3. The source filenames differ. This is conditional. Errors are shortest circular distances from pi. Threshold 0.1 rad. Optional allowance 0.005 rad per mean, not an estimate of true precision.',
        pairing='IDs are zero-based. Pair labels are one-based in table order. Common rows use identical pairs across views. The common worst is the worst over eight edges. The common mean averages all eight.',
        geometry='The geometry check supposes the tables preserve left-to-right label order. A centered line reflection would require a common midpoint. The other reference pairing uses a uniform ring. Neither geometry is asserted. For the two renderings an affine map has free positive scale and free shift. Minimum possible equal pixel tolerance or multiplier of the reported spreads across all points. No standard errors or probabilities.',
        independence='For independent circular angles A, B, E exp(i(A-B)) = E exp(iA) times conjugate E exp(iB). R is its magnitude. Values use conventional circular SD, if applicable. If SD means centered linear RMS around each phase center, cos(x) >= 1-x²/2 gives a separate bound. These are implications of two definitions, not measured moments. If the quoted SD has another meaning, neither numerical conversion is warranted.',
        phase_summary=summary,checks=cross,mirror=pairs.index(MIRROR),opposite_in_label_ring=pairs.index(HALF),
        fits=fits,rows=full)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    out=json.dumps(results(),allow_nan=False,separators=(',',':'))+'\n'
    if args.out:args.out.write_text(out)
    else:print(out,end='')

