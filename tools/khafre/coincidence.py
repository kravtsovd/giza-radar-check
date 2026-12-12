"""Two accidental-looking peak alignments. See coincidence_plan.json."""
import argparse, json
from itertools import combinations
from pathlib import Path
from continuation import np,first,sha,check,write,HERE,H,GAPS,DATES,WAVELENGTHS,phases,sweep
PLAN,FILE=(HERE/'coincidence_plan.sha256').read_text().split()
check(HERE/FILE,PLAN)


def grid(work,date,target):
    gap=GAPS[0]
    name=sweep.name(date,gap,850)
    label=work/('extension_'+name+'_0_0_'+str(target)+'.npz')
    with np.load(label,allow_pickle=False) as fp:
        expected=fp['profiles'][0,0]
        peers=fp['peers'][0]
    if target==648:
        with np.load(work/('scores_'+name+'.npz'),allow_pickle=False) as fp:
            assert str(fp['key'])==first.code_hash()
            table=fp['table'][0,0,0,0,0]
    else:
        y,ref,scale,dt,_=first.get_arrays(work,date,gap)
        table=np.zeros((33,8,33))
        depths=target+np.arange(-16,17)*8
        for j,i in np.ndindex(33,8):
            u=y[0,0,j,i]-ref
            row,err=phases(u,scale[0,0,j,i],dt,WAVELENGTHS[0],i,depths,j==0)
            table[j,i]=row
    np.testing.assert_allclose(expected,table[0],atol=1.e-10,rtol=0.)
    np.testing.assert_allclose(peers,table[1:,:,16],atol=1.e-10,rtol=0.)
    return table


def peaks(row):
    return np.flatnonzero((row==row.max())&(row>0))


def summarize(raw,z,i,focus_index):
    # ignore black ties and count a repeated position only when the mark itself carries both scores.
    rest=np.delete(raw,i,axis=1)
    target=raw[:,i]
    curve=target.mean(1)
    local=rest.mean(2)
    support=(target>np.median(rest,axis=1)).sum(1)
    horizontal=(local>=curve[:,None]).sum(1)
    vertical=(curve[:,:,None]>=curve[:,None,:]).sum(1)-1
    success=(horizontal<=1)&(vertical<=1)&(support>=6)
    top=[peaks(a) for a in curve]
    matches=[]
    for l,r in combinations(range(3),2):
        if len(top[l])!=1 or len(top[r])!=1 or top[l][0]!=top[r][0]: continue
        n=top[l][0]
        vals=target[[l,r],:,n]
        shared=(vals>0).all(0)
        scaled=vals/vals.sum(1,keepdims=True)
        smaller=np.minimum(scaled[0],scaled[1]).sum()
        minus=[]
        for omit in range(8):
            loo=np.delete(target[[l,r]],omit,axis=1).mean(1)
            minus.append([z[peaks(x)] for x in loo])
        same=sum(all(len(d)==1 and d[0]==z[n] for d in row) for row in minus)
        data=dict(pair=[DATES[l],DATES[r]],depth=z[n],unique_deletions_preserving=same,
                  shared_positive_marks=np.flatnonzero(shared)+1,
                  sum_minimum_shares=smaller,
                  two_date_support_min=int(min(support[[l,r],n])),
                  two_date_layout_worst=int(max(horizontal[[l,r],n])),
                  all_date_support_min=int(min(support[:,n])),
                  all_date_layout_worst=int(max(horizontal[:,n])))
        if i==0:data.update(leave_one_out_top_depths=minus,shared_scores=vals)
        matches.append(data)
    out=dict(index=i,passes_all_dates=z[success.all(0)],matches=matches)
    if i==0:
        n=focus_index
        out.update(center=z[n],best_m=[z[a] for a in top],horizontal=horizontal[:,n],
                   vertical=vertical[:,n],support=support[:,n],mark_scores=target[:,:,n],
                   compet_median=np.median(rest[:,:,:,n],axis=1),
                   horizontal_all=horizontal,vertical_all=vertical,support_all=support,
                   pass_by_date=[z[x] for x in success])
    return out


def report(work,target):
    v=np.stack([grid(work,d,target) for d in DATES])
    n={648:3,1200:14}[target]
    coord=target+np.arange(-16,17)*8
    rows=[summarize(v,coord,i,n) for i in range(33)]
    assert rows[0]['matches'] and rows[0]['matches'][0]['depth']==coord[n]
    found=rows[0]['matches'][0]
    other=[a for a in rows[1:] if a['matches']]
    def qualifies(x):
        return x['two_date_support_min']>=found['two_date_support_min'] and x['two_date_layout_worst']<=found['two_date_layout_worst']
    return dict(dates=DATES,grid_m=coord,all_passed_indices=[a['index'] for a in rows if len(a['passes_all_dates'])],
        other_layouts_with_pair=len(other),others_with_pair_as_strong=[a['index'] for a in other if any(map(qualifies,a['matches']))],
        rows=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,required=True)
    work=parser.parse_args().work
    draws={}
    for target in (648,1200):
        body=report(work,target)
        draws[str(target)]=body
        central=body['rows'][0]
        print(target,central['center'],central['horizontal'],central['vertical'],central['support'])
        print('matches',body['other_layouts_with_pair'],body['others_with_pair_as_strong'],body['all_passed_indices'])
        for row in central['matches']:
            print('pair',row['pair'],row['shared_positive_marks'],row['sum_minimum_shares'],row['unique_deletions_preserving'])
    write(work/'coincidence.json',dict(plan=PLAN,script=sha(Path(__file__)),draws=draws))

