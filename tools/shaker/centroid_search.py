"""Scan both predicted first orders. Neither displacement nor frequency enters the search.
https://github.com/kravtsovd/giza-radar-check/issues/4#issuecomment-7693194331
For the lag-one measurement see centroid.py. Physical locations and derivatives use the SICD image headers.
"""
from centroid import (np,si,read,layout,Path,source_files,sha,pick,dump,argparse,
                      rate,setup,signal_at,history,extended,TAU)
from time import sleep

PLAN='https://github.com/kravtsovd/giza-radar-check/issues/4#issuecomment-7693194331'

def build(g,ka,n):
    h,fc,t,meta=setup(g,ka,n)
    df=1./(len(t)*np.mean(np.diff(t)))
    freq=np.arange(1,len(t)//2+1)*df
    keep=(freq>=.50)&(freq<=5.)
    freq=freq[keep]
    assert len(freq)>2
    shifts=np.rint(freq*abs(g['gradient'])/g['spacing']).astype(int)
    assert shifts.min()>0
    return dict(h=h,fc=fc,t=t,clock=meta,df=df,freq=freq,shifts=shifts)

def scan(x,pts,rule):
    npt=len(pts)
    f=rule['freq']
    m=len(f)
    s=rule['shifts']
    t=rule['t']
    rc=np.repeat(pts,2*m,axis=0)
    rc[:,1]+=np.tile(np.r_[-s,s],npt)
    a,inv=np.unique(rc,axis=0,return_inverse=True)
    tr=[]
    checks=[]
    for i in np.array_split(np.arange(len(a)),int(np.ceil(len(a)/160))):
        v,err=signal_at(x,a[i],rule['h'],rule['fc'])
        q,quality=history(v,False)
        tr.append(q)
        checks.append(err)
        sleep(.04)
    v=np.concatenate(tr,axis=1)
    tau=t-t.mean()
    wave=np.exp(-1j*TAU*np.outer(f,tau))
    power=np.abs(np.einsum('ft,tx->fx',wave,v-v.mean(0)))**2
    assert np.isfinite(power).all() and np.all(power.sum(0)>0)
    share=power/power.sum(0)
    lookup=inv.ravel().reshape(npt,2,m)
    result=dict(bin_hz=rule['df'],frequencies=f,positive_offsets=s,
          distinct_pixels=len(a),direct_max_relative_error=max(checks))
    for label,order in [('predicted',lookup),('reversed_offsets',lookup[:,:,::-1])]:
        # lookup changes location at each frequency without using the ground curve.
        per_side=share[np.arange(m),order]
        series=per_side.min(1)
        win=series.argmax(1)
        score=series[np.arange(npt),win]
        selected=order[np.arange(npt),:,win]
        assert np.allclose(per_side[np.arange(npt),:,win],share[win[:,None],selected])
        result[label]=dict(target_shares=per_side[0],score=series,peak_hz=f[win],
            max_score=score,beat=np.sum(score[0]>score[1:]),comparison_max=score[1:].max(),
            target_shift=(s if label=='predicted' else s[::-1])[win[0]],
            target_peak_each_side_hz=f[share[:,selected[0]].argmax(0)],target_winning_series=v[:,selected[0]])
    return result

def measure(base,i,row):
    x,z,j=source_files(base,row)
    center=np.array(row['candidate_row_col'])-j['origin']
    g=layout(z,dict(radial_rms_mm=0))
    ka=rate(base/f't{i}.xml',z)
    pts=pick(x.T,center,(z['Grid/Row/SS'],g['spacing']))
    grid={str(n):build(g,ka,n) for n in (100,128)}
    border=max(max(v['shifts']) for v in grid.values())
    both=np.vstack((pts-[0,border],pts+[0,border]))
    ext,lc,records=extended(base,x.T,both,j,row,extra=64)
    origins=lc[:len(pts)]+[0,border]
    assert np.array_equal(ext[tuple(origins.T)],x.T[tuple(pts.T)])
    output=dict(url=row['url'],header=row['xml_sha256'],chip=j['chip_sha256'],
       location=pts+j['origin'],clock_gradient=g['gradient'],spacing_m=g['spacing'],
       extra=records,runs={})
    for name,rule in grid.items():
        v=scan(ext,origins,rule)
        output['runs'][name]=v
        print(i,name,*[str((label,round(float(v[label]['peak_hz'][0]),4),
              round(float(v[label]['max_score'][0]),4),int(v[label]['beat'])))for label in ('predicted','reversed_offsets')])
    return output

def score(path,reference):
    out=read(path)
    truth=read(reference)
    results={}
    for k in ('100','128'):
        for mode in ('predicted','reversed_offsets'):
            summary={}
            for i,r in out['trials'].items():
                source=truth['trials'][i]
                assert source['source']['position_rc']==r['location']
                expected=source['tests']['phase_positive']['peak_ground']['hz']
                rec=r['runs'][k]
                use=rec[mode]
                freq=np.array(use['peak_hz'])
                ok=abs(freq-expected)<=rec['bin_hz']+1.e-12
                summary[i]=dict(ground=expected,detected=freq[0],hit=ok[0],
                  beat=use['beat'],other_hits=int(ok[1:].sum()),passed=bool(ok[0] and use['beat']>=31))
            passed=[i for i,s in summary.items() if s['passed']]
            results[k+'_'+mode]=dict(summary=summary,passes=passed,both_tones={'2','3'}.issubset(passed),
                    wider=len(set(passed)&{'4','5','8','9'})>=3)
            print(k,mode,'successes',passed)
    return dict(measurement_sha256=sha(path.read_bytes()),curve_reference_sha256=sha(reference.read_bytes()),
                results=results)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path)
    p.add_argument('--forecast',type=Path,required=True)
    p.add_argument('--velocity',type=Path)
    p.add_argument('--score',type=Path)
    a=p.parse_args()
    if a.folder:
        assert not a.velocity and not a.score
        _,_,cases=si.config(a.folder)
        r={i:measure(a.folder,i,cases[i]) for i in (2,3,4,5,8,9)}
        dump(a.forecast,dict(plan=PLAN,code_sha256=sha(Path(__file__).read_bytes()),
              lag_method_sha256=sha(Path(__file__).with_name('centroid.py').read_bytes()),trials=r))
    else:
        assert a.velocity and a.score
        dump(a.score,score(a.forecast,a.velocity))

if __name__=='__main__':
    main()

