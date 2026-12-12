"""Repeat the historical single-location detector after changing only point strength. See contrast-plan.json."""
from contrast import *
def measure(s,f,db_levels,original,mm,phases,benchmark):
    # the contrast calibration uses the stationary isolated point even where motion spreads energy.
    amp=np.repeat(mm,len(phases))
    phase=np.tile(phases,len(mm))
    motions=wave(s,f,amp,phase)
    pt=s['reference']*transfer(s,motions)
    if f==2.:
        indices=[int(np.argmin(abs(amp-x)))+1 for x in PLAN['primary_mm']]
        assert np.array_equal(amp[np.array(indices)-1],PLAN['primary_mm'])
        residual=(s['real'][:,None]+pt[:,[0]+indices]-s['mixed'])
        assert np.max(abs(residual))<2e-7*s['reference']
    output=[]
    for i,level in enumerate(db_levels):
        gain=10.**((level-original)/20.)
        Y=s['real'][:,None]+gain*pt
        marks=assess(s,f,Y,amp,motions)
        o=dict(focused_dB=level,gain_multiplier=gain)
        for k,val in marks.items():
            o[k]=val.reshape(len(mm),len(phases)) if np.ndim(val) else val
        o['n_pass']=np.sum(o['passes'],axis=1).tolist()
        if i==len(db_levels)-1 and f==2.:
            for k in ['amplitude_mm','R2','passes','coherence']:
                expected=np.array(benchmark['main'][k])
                actual=o[k][np.array(indices)//len(phases),0]
                assert np.max(abs(expected.astype(float)-actual))<1e-6
        output.append(o)
    return output

def describe_all(rows,f,mm,names):
    y=np.array([[row['passes'] for row in r[str(f)]] for r in rows])
    assert y.shape==(8,len(names),len(mm),8)
    return {key:dict(passes=int(np.sum(q)),zero_phase_by_level=q[:,:,0].sum(0),
                 zero_phase_by_level_sparse=q[:4,:,0].sum(0),zero_phase_by_level_dense=q[4:,:,0].sum(0),
                 all_initial_by_level=q.sum((0,2)),by_phase=np.sum(q,axis=0),
                 all_eight_blocks_per_level=np.sum(q.all(0),axis=1),
                 all_initial_per_block=q.sum(-1))
            for key,q in zip(names,y.transpose(1,0,2,3))}

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Testing requires assertions')
    parser=ArgumentParser()
    parser.add_argument('--capella-dir',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    q=HERE/'contrast.json'
    focused=read(q)
    assert focused['plan']==finger(PATH) and all(finger(HERE/k)==v for k,v in focused['code'].items())
    record=read(HERE/'apex-response.json')
    assert all(finger(HERE/k)==h for k,h in record['code'].items())
    old=record['blocks']
    mm=np.array(EXP['levels_mm'])
    names=[str(k) for k in EXP['levels_dB']]+['real_pick','archived']
    freqs=[2.,2.3]
    results=[]
    with TemporaryDirectory() as temp:
        baseline=build(temp)
        for row,rep,benchmark in zip(ROWS,focused['rows'],old):
            assert row['id']==rep['id']==benchmark['id']
            s=project(args.capella_dir,row,baseline)
            assert rep['identity']==s['identity']
            ref=rep['measures']['uniform']['whole']
            A=ref['isolated_dB'];levels=EXP['levels_dB']+[ref['real_dB'],A]
            o={str(f):measure(s,f,levels,A,mm,PHASE,benchmark) for f in freqs}
            o['id']=row['id']
            print(row['id'],o['2.0'][5]['n_pass'],o['2.0'][-2]['n_pass'],flush=True)
            results.append(o)
    summary={str(f):describe_all(results,f,mm,names) for f in freqs}
    detail=dict(contrast=finger(q),code=finger(Path(__file__)),decision=EXP['decision'],names=names,
                initial_rad=PHASE,peak_mm=mm,frequencies=freqs,blocks=results)
    args.out.write_text(json.dumps(detail,default=save,allow_nan=False,separators=(',',':'))+'\n')
    concise=dict(contrast=finger(q),code=finger(Path(__file__)),detail=finger(args.out),names=names,summary=summary,
               initial_rad=PHASE,peak_mm=mm,frequencies=freqs,source=EXP['sources'],decision=EXP['decision'],limits=EXP['limits'])
    target=args.out.with_name('contrast_summary.json')
    assert target!=args.out
    target.write_text(json.dumps(concise,default=save,allow_nan=False,indent=1)+'\n')
    print(finger(args.out),finger(target))

