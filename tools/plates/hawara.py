"""Independent arithmetic from a 2015 interview. The drawings are interpreted claims.
analysis. Timestamped frames and unit labels in hawara_dimensions.json.
"""
from pathlib import Path
import hashlib, json, math, statistics, collections, itertools
from decimal import Decimal

ROOT=Path(__file__).resolve().parent
FILE=ROOT/'hawara_dimensions.json'
D=json.loads(FILE.read_bytes())
# SI definitions. International foot; 43,560 square feet to the acre.
SQ=.3048**2
AC=43560*SQ


def r(x):return round(x,6)


def allrows(matrix):
    return sorted(set(v for row in matrix for v in row[:2]))


def products(key):
    rows=D[key]
    base=D['summary'][key]
    total=math.fsum(v[2] for v in rows)
    total_ft=sum(v[3] for v in rows)
    prod=math.fsum(w*h for w,h,_,_ in rows)
    ids=[i for i,(w,h,a,_) in enumerate(rows,1) if abs(w*h-a)>.500001]
    # Conservative: let every printed dimension vary by half a last digit.
    # Separately test whether the displayed area can then intersect its own rounding interval.
    def interval(v):
        z=Decimal(str(v))
        unit=10.**z.as_tuple().exponent
        return v-unit/2,v+unit/2
    impossible=[]
    for i,(w,h,a,f) in enumerate(rows,1):
        x,y=interval(w),interval(h)
        left,right=interval(a)
        if x[0]*y[0]>right or x[1]*y[1]<left:impossible.append(i)
    areas=collections.Counter(row[2] for row in rows)
    xy=collections.defaultdict(list)
    for i,(w,h,a,_) in enumerate(rows,1):xy[tuple(sorted((w,h)))].append((i,a))
    dim=[dict(pair=p,rows=v) for p,v in xy.items() if len(v)>1]
    vals=[t for row in rows for t in row[:2]]
    return dict(n=len(rows),total_m2=r(total),displayed_m2_in_summary=base[0],ft2=total_ft,
        printed_sq_ft_sum_check=base[1]==total_ft,dimensions_m2=r(prod),difference=r(total-prod),
        rounded_fails_on_printed_numbers=ids,still_disjoint_under_rounding=impossible,
        mean_m2=r(total/len(rows)),mean_ft2=r(total_ft/len(rows)),acres=r(total/AC),
        distinct_areas=len(areas),increasing_steps=sum(a[2]<b[2] for a,b in zip(rows,rows[1:])),
        repeated_dimensions=dim,unique_lengths=sorted(set(vals)),visible_lengths=len(vals),
        grid_3p8_count=sum(abs(v/3.8-round(v/3.8))<1.e-8 for v in vals),
        displayed_product_error_m2=[r(w*h-a) for w,h,a,_ in rows])


def main():
    q={k:products(k) for k in ('blue','red','yellow')}
    p=D['passages']
    q['passages']=dict(n=len(p),sum_m=r(math.fsum(row[0] for row in p)),sum_ft=sum(row[1] for row in p),
      grid_3p8_count=sum(abs(v/3.8-round(v/3.8))<1.e-8 for v,_ in p))
    assert (q['blue']['n'],q['red']['n'],q['yellow']['n'],len(p))==(31,32,19,29)
    main=q['blue']['total_m2']+q['red']['total_m2']
    large=main+q['yellow']['total_m2']
    tallies=dict(two_tables_m2=r(main),two_tables_acres=r(main/AC),all_three_m2=r(large),
                 all_three_acres=r(large/AC),bounding_rectangle_acres=r(math.prod(D['spoken']['area_m'])/AC),
                 blue_printed_mean=D['summary']['blue'][3],blue_rounded_mean=round(q['blue']['mean_m2']),
                 blue_implied_from_ft2=r(D['summary']['blue'][4]*SQ),
                 example_ft_lower_bounds_m={k:r(x*.3048) for k,x in D['depth_min_ft'].items()})
    q['tallies']=tallies
    q['source']=D['video']
    q['sha256']=hashlib.sha256(FILE.read_bytes()).hexdigest()
    q['limits']='The 3.8 m lattice is descriptive and was selected after reading the inputs. It cannot give the sensor resolution. Similar units do not establish common coordinates. Areas come from drawn rectangles.'
    (ROOT/'hawara_totals.json').write_text(json.dumps(q,indent=1,allow_nan=False)+'\n')
    for k in ('blue','red','yellow'):
        print(k,[(s,q[k][s]) for s in ('distinct_areas','mean_m2','grid_3p8_count','rounded_fails_on_printed_numbers','still_disjoint_under_rounding')])
    print(tallies,q['passages'])


if __name__=='__main__':
    main()

