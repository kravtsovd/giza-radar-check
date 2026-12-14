"""Read the 900 historical muon bins and check the printed control.
Usage: python muon_grid.py directions.csv [--verify results.json]
See the 1970 Science paper, pages 836-839, figures 8 to 11.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,statistics
from pathlib import Path
from alvarez_directions import bin_angles,angles_from_displacement,bin_solid_angle,zenith_angle

# The count grid is wider than the paper's exclusion cone. Preserve both populations.
PLAN="https://github.com/kravtsovd/giza-radar-check/issues/37"
PAPER="https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=5"
def cells(src):
    grid={}
    for d in csv.DictReader(src.read_text(encoding='utf8').splitlines()):
        i,j=int(d['row']),int(d['col'])
        a,b=bin_angles(i,j)
        n,m=int(d['observed']),int(d['predicted'])
        assert (i,j) not in grid and min(n,m)>=0
        lo,hi=[fun(zenith_angle(a+s*1.5,b+t*1.5) for s in (-1,1) for t in (-1,1)) for fun in [min,max]]
        values=[None if d[name] in ('','dot1') else int(d[name]) for name in ('printed_deviation','chamber_illustration')]
        grid[i,j]=dict(i=i,j=j,theta=a,phi=b,zen=zenith_angle(a,b),near=lo,far=hi,
            solid=bin_solid_angle(i),n=n,b=m,z=(n-m)/math.sqrt(m) if m else None,
            real=values[0],changed=values[1])
    assert len(grid)==900
    return grid

def stats(bins):
    n=sum(e['n'] for e in bins);b=sum(e['b'] for e in bins)
    return dict(count=len(bins),observed=n,predicted=b,mean=n/len(bins),
          median=statistics.median(e['n'] for e in bins),
          range=[fun(e['n'] for e in bins) for fun in [min,max]],
          per_steradian=n/sum(e['solid'] for e in bins),
          difference=n-b,relative=(n-b)/b,
          pooled_residual=(n-b)/math.sqrt(b))

def fit(bins):
    chi=sum(e['z']**2 for e in bins)
    edited=sum(((1591 if (e['i'],e['j'])==(19,17) else e['n'])-e['b'])**2/e['b'] for e in bins)
    agree=[e for e in bins if e['real']==round(e['z'])]
    fail=[dict(row=e['i'],col=e['j'],value=e['z'],reported=e['real']) for e in bins if e not in agree]
    return dict(n=len(bins),chi_squared=chi,chi_squared_if_damaged_cell_1591=edited,
         rounded_match=len(agree),rounding_disagreements=fail,range=[min(e['z'] for e in bins),max(e['z'] for e in bins)])

def check(src):
    grid=cells(src);allbins=list(grid.values())
    mid=[grid[r,c] for r in [14,15] for c in [14,15]]
    cone=[e for e in allbins if e['zen']<=35]
    rings={str(a)+'-'+str(b):stats([e for e in cone if a<=e['zen']<b]) for a,b in [(0,10),(10,20),(20,30),(30,35)]}
    axis=[]
    for east in [15.5,15.6,13.5]:
        for rise in [20,25,30,40,60]:
            a,b=angles_from_displacement(-east,-4,rise)
            i,j=[math.floor((x-45)/3) for x in (a,b)]
            q=grid[i,j]; zen=zenith_angle(a,b)
            near=[f for f in allbins if abs(f['i']-i)<=1 and abs(f['j']-j)<=1]
            axis.append(dict(east=east,north=4,rise=rise,theta=a,phi=b,zenith=zen,in_cone=zen<=35,
               bin_fully_inside=q['far']<=35,bin_partly_inside=q['near']<=35<q['far'],row=i,col=j,
               observed=q['n'],predicted=q['b'],residual=q['z'],
               rank_by_counts_in_cone_if_included=1+sum(e['n']>q['n'] for e in cone),
               adjacent_nine_with_no_angle_cut=stats(near)))
    ref=[10698,11019,10499,11318,11900]
    sums=[[sum(grid[r,c]['n'] for r in range(t,t+8)) for c in range(9,14)] for t in range(23)]
    assert [k for k,v in enumerate(sums) if v==ref]==[11]
    shade=[grid[r,c] for r in range(14,17) for c in range(5,10)]
    core=[e for e in shade if e['changed']>3]
    delta=[e['changed']-e['real'] for e in shade]
    # Same observations in both figures. Invert z=(N-B)/sqrt(B) only as a sensitivity calculation.
    def deficit(e,t):
        q=e['changed']+t
        return e['b']-((math.sqrt(q*q+4*e['n'])-q)*.5)**2
    bounds=[sum(deficit(e,t) for e in shade) for t in [-.5,0,.5]]
    denom=sum(q*q for q in delta)
    amp=sum(e['z']*q for q,e in zip(delta,shade))/denom
    hi=max(cone,key=lambda e:e['z'])
    return dict(protocol=PLAN,source=PAPER,sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
       row_and_col='zero based from NW. North to south by row. West to east by column.',
       counts=stats(allbins),alternate_total_if_damaged_1591=stats(allbins)['observed']+10,
       fit_over30=fit([q for q in allbins if q['b']>30]),fit_at_least30=fit([q for q in allbins if q['b']>=30]),
       predicted_exactly30=[[e['i'],e['j'],e['n']] for e in allbins if e['b']==30],
       tanaka_2016=dict(source='https://gi.copernicus.org/articles/5/427/2016/gi-5-427-2016.pdf#page=5',
                         matching_rows_inclusive=[11,18],columns_inclusive=[9,13],observed=sums[11],matching_windows=1,windows_checked=23),
       central_four=stats(mid),central_members=mid,centered_in_35=stats(cone),fully_in_35=stats([e for e in allbins if e['far']<=35]),
       touching_35=stats([e for e in allbins if e['near']<=35]),rings=rings,
       highest_residual_in_35=hi,axis=axis,
       axis_entry_height={str(x):math.hypot(x,4)/math.tan(math.radians(35)) for x in [15.5,15.6,13.5]},
       injection=dict(rows_inclusive=[14,16],columns_inclusive=[5,9],stats=stats(shade),
          members=shade,actual_printed=[e['real'] for e in shade],illustration_printed=[e['changed'] for e in shade],
          printed_difference=delta,actual_max=max(e['z'] for e in shade),actual_min=min(e['z'] for e in shade),
          printed_over3=len(core),over3_cells_actual=stats(core),changed_over3_outside=sum(e not in shade and e['changed'] is not None and e['changed']>3 for e in allbins),
          conditional_count_reduction_min_nominal_max=bounds,
          shape_coefficient_of_real_on_printed_difference=amp,
          interpretation='The simulation changes the expected counts. The difference of rounded standardized panels gives only an approximate template. The observed counts are reused. A model reduction need not equal a real void excess.'),
       caution='These are descriptive diagnostics. The fit shares observations and nuisance parameters among bins. The paper supplies no response matrix, bin covariance or track intercepts. It fitted about 40 versions. No p value, coverage guarantee or exact void fraction follows.')

def rounded(r):
    if isinstance(r,float):return round(r,8)
    if isinstance(r,list):return [rounded(d) for d in r]
    if isinstance(r,dict):return {k:rounded(v) for k,v in r.items()}
    return r
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv',type=Path);p.add_argument('--verify',type=Path)
    args=p.parse_args(); res=rounded(check(args.csv))
    if args.verify:
        assert json.loads(args.verify.read_text())==res
        print('900 cells verified')
    else:print(json.dumps(res,indent=2,allow_nan=False))

