"""Evaluate phase response on single positions and on fixed contiguous runs.

Original figure reproduction and forward interventions answer different questions.
Only a difference from a known baseline counts as a recovery of an injected input.
The gate at the original label is reported separately from recovery by a free search.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
from scipy import ndimage
import injection_field as w
from injection_field import DEPTH, TWO, P, N, CENTERS, SAMPLE, POSITIONS, PLAN, STEP
import x50
import focus
import sweep
import precision
from precision_map import record

INDEX=139
THRESHOLD=322
BANKS={'G':2.,'F':88.57}
SINGLE=np.array([INDEX])
MODELS=('motion','series','odd','single','even','skew')
DIRECT=1.e-8


def err_grid(a,b):
    return (abs(a[...,[0,1,3,4]]-b[...,[0,1,3,4]]).max(axis=-1)>1.e-8)


def grid_disagrees(a,b):
    err=abs(a-b)
    return dict(pairs=int(len(a.reshape(-1,5))),shift=int((err[...,:2].max(axis=-1)>1.e-8).sum()),
                context=int((err[...,3:].max(axis=-1)>1.e-8).sum()),max_shift_px=float(err[...,:2].max()),
                max_coherence_error=float(err[...,2].max()))


def trace(v,reference,spacing):
    a=(v[...,:2]-reference)*spacing
    return a[...,0]+1j*a[...,1]


def phasors(y,fr):
    # for a real displacement a cosine and sine resolve the two coordinates independently.
    a=fr*CENTERS
    design=np.column_stack([np.cos(a),np.sin(a)])
    b=np.stack([y.real,y.imag],axis=1)
    coeff=np.linalg.lstsq(design,b,rcond=None)[0]
    p=coeff[0]-1j*coeff[1]
    residual=b-w.multiply(design,coeff)
    return p,dict(xy_cos_sin_m=coeff.T.tolist(),xy_amplitude_mm=(abs(p)*1000).tolist(),
             xy_phase_rad=np.angle(p).tolist(),residual_norm_fraction=w.rel(residual,b),
             observed_rms_mm=float(np.linalg.norm(b)*1000/np.sqrt(N)))


def pick(score,ratio,label):
    # Argmax on the whole grid with no post hoc recentering.
    out={}
    hits=[]
    for name,valid in [('positive',score>0),('ellipse',(score>0)&(ratio>.3))]:
        chosen=np.where(valid,score,-np.inf).argmax(axis=0)
        ok=valid.any(axis=0)
        error=abs(DEPTH[chosen]-label)
        success=ok&(error<=.25+1.e-10)
        hits.append(success)
        distribution=np.bincount(chosen[ok],minlength=len(DEPTH))
        j=int(distribution.argmax())
        out[name]=dict(valid=int(ok.sum()),recovered=int(success.sum()),
                       mode_label=float(DEPTH[j]) if ok.any() else None,mode_count=int(distribution[j]),
                       passes=bool(success.sum()>=THRESHOLD),bits=np.packbits(success).tobytes().hex())
    return out,hits


def scores(y,info,sites,label,detail=False):
    assert y.shape==(len(sites),N)
    allhits=[]
    centers=[]
    for v,s in zip(y,sites):
        phase=info['delta']*TWO*CENTERS/info['s'][s]
        a,b=focus.fits(v,DEPTH[:,None]*phase,P)
        sel,hits=pick(a,b,label)
        row=int(abs(DEPTH-label).argmin())
        # Include the rounded grid label and the exact imposed frequency.
        e,r=focus.fits(v,label*phase[None,:],P)
        gates=(a[row]>0)&(b[row]>.3)
        allhits.append([*hits,gates,((e[0]>0)&(r[0]>.3))])
        sel.update(label_grid=float(DEPTH[row]),at_label_score=w.stats(e[0]),at_label_ratio=w.stats(r[0]),
                   at_label_pass=int(allhits[-1][-1].sum()),rounded_label_pass=int(gates.sum()))
        centers.append(sel)
    hit=np.array(allhits,dtype=bool)
    where=int(np.flatnonzero(sites==(INDEX if len(sites)>1 else sites[0]))[0])
    result={'center':centers[where]}
    if len(sites)>1:
        assert np.array_equal(sites,POSITIONS)
        run=ndimage.binary_opening(hit,structure=np.ones((10,1,1),bool))
        result.update(ten_in_a_row=run.any(axis=0).sum(axis=-1).tolist(),
                      positions_at_label=hit[:,-1].sum(axis=-1).tolist(),
                      center_in_run=run[where].sum(axis=-1).tolist())
    if detail:result['positions']=centers
    return result,hit


def summaries(base,observed,fixed,changed,info,sites,label):
    y=trace(observed,changed,info['spacing'])
    prior=trace(base,fixed,info['spacing'])
    dy=y-prior
    delta=observed[...,:2]-base[...,:2]
    flip=abs(observed[...,3:]-base[...,3:]).max(axis=-1)
    where=int(np.flatnonzero(sites==(INDEX if len(sites)>1 else sites[0]))[0])
    search,hit=scores(dy,info,sites,label)
    absolute,_=scores(y,info,sites,label)
    freq=TWO*info['delta']*label/info['s'][sites[where]]
    p,fit=phasors(dy[where],freq)
    info_stats=dict(response=search,raw=absolute,fit=fit,
                     raw_hash=w.grid_hash(observed),context_changed=int((flip[where]>1.e-8).sum()),
                     context_jump_001=int((flip[where]>=.01-1.e-9).sum()),
                     grid_resolved=int((abs(delta[where]).max(axis=-1)>1.e-8).sum()),
                     coherence_median=float(np.median(observed[where,:,2])),
                     coherence_change=w.stats(observed[where,:,2]-base[where,:,2]),
                     residual_by_position_mm=(np.linalg.norm(dy,axis=1)*1000/np.sqrt(N)).tolist())
    return info_stats,hit,dy[where],p


def plumbing(info,idx):
    phase=TWO*CENTERS*info['delta']*13.25/info['s'][idx]
    z=np.exp(1j*phase)
    ideal=scores(z[None,:],info,np.array([idx]),13.25)[0]['center']
    axial=scores(z.real[None,:].astype(complex),info,np.array([idx]),13.25)[0]['center']
    assert ideal['ellipse']['recovered']==402 and axial['positive']['recovered']==402
    assert axial['ellipse']['recovered']==0
    return dict(circle=ideal,one_axis=axial)


def quality(bank,spectrum,kind,point_base=None):
    parts=[]
    for i,x in enumerate(spectrum):
        if point_base is not None:
            x=x-point_base[i]
        ref=bank.banks[i] if kind=='whole' else bank.banks[i][:,bank.j]
        parts.append(w.rel(x,ref)**2)
    return parts


def eval_bank(sc,work,case,tag,data,lo,idx,quick=False):
    gap=BANKS[tag]
    info,fields,raw,meta=w.grid_info(sc,case,work,gap)
    bank=w.Addition(info,meta,fields,data,lo,idx)
    model=bank.parameters(13.25,.2)
    gain,original=w.gain(info,fields,idx)
    checks=grid_disagrees(original,raw[idx,SAMPLE])
    qa=dict(inputs=meta,geometry=info['pts'][idx].tolist(),scale=float(info['s'][idx]),phase_plan=model,
            phase_reference='zero at imposed center',null_labels=[bank.znull,bank.zslope],
            calibration=gain,calibration_baseline=checks,ideal=plumbing(info,idx))
    ix=np.array([idx])
    previous=focus.reference(raw)
    start=time.monotonic()
    result={}
    values={}
    raw_data={}
    matrices={}
    masks={}
    series_tests={}
    points=POSITIONS if idx==139 and not quick else ix
    fixed=previous
    def one(name,kind='patch',z=13.25,beta=.2,phase=0.,model='motion',scr=10,wide=False):
        sites=points if wide else ix
        all_sites=np.r_[sites,149:169] if kind=='whole' else sites
        add=bank.spectrum(kind,z,beta,phase,model,scr)
        changed=bank.apply(add,kind)
        got,err=w.checkout(info,changed,all_sites)
        base=raw[sites]
        point_base=None
        before=fixed
        if kind=='point' and beta!=0:
            before_raw=raw_data['pt0_'+str(scr)]
            assert before_raw.shape==base.shape
            base=before_raw
            point_base=bank.spectrum('point',z,0,phase,'motion',scr)
        reference=focus.reference(got) if kind=='whole' else fixed
        observed=got[:len(sites)]
        d,h,y,p=summaries(base,observed,before,reference,info,sites,z)
        d.update(kind=kind,model=model,label=float(z),beta_rad=float(beta),phase_rad=float(phase),
                max_direct_look_error=err,add_fraction=quality(bank,add,kind,point_base))
        if kind=='point':d['scr_dB']=scr
        if kind=='whole':
            d['fixed_reference_response']=summaries(base,observed,before,fixed,info,sites,z)[0]['response']
            d['reference_change_median_px']=np.median(abs(reference-fixed),axis=0).tolist()
        if kind=='patch' and beta==0:
            qa['zero_modulation']=grid_disagrees(observed,base)
            qa['zero_modulation']['identical']=bool(np.array_equal(base,observed))
            assert qa['zero_modulation']['shift']==0 and qa['zero_modulation']['context']==0
        if model=='series':
            comp={'patch':'patch','whole':'whole','point':'pt_10'}[kind]
            original_add=bank.spectrum(kind)
            diff=[w.rel(x-y,y) for x,y in zip(add,original_add)]
            # Verify synthesis before taking the discrete peak. A small field error need not imply the same grid.
            assert max(diff)<DIRECT
            before_grid=raw_data[comp]
            if len(before_grid)!=len(got):
                raise ValueError((comp,len(before_grid),len(got)))
            equal=grid_disagrees(got,before_grid)
            equal.update(spectrum_error=diff,mask_changes=int((h!=masks[comp]).sum()))
            changed_idx=np.argwhere(err_grid(got,before_grid))
            equal['differences']=[[int(all_sites[i]),int(k-850),got[i,k].tolist(),before_grid[i,k].tolist()] for i,k in changed_idx]
            series_tests[kind]=equal
        raw_data[name]=got
        masks[name]=h
        values[name]=y
        matrices[name]=p
        result[name]=d
        print('run',case,tag,idx,name,len(all_sites),round(time.monotonic()-start,1),flush=True)
    one('null',beta=0)
    if quick:
        one('patch')
        one('static_series',model='series')
        for scr in [0,10,20]:
            one('pt0_'+str(scr),'point',beta=0,scr=scr)
            one('pt_'+str(scr),'point',scr=scr)
        one('static_point','point',model='series')
        one('patch_single',model='single')
        one('patch_odd',model='odd')
    else:
        for kind,key in [('patch','patch'),('point','pt_10'),('whole','whole')]:
            if kind=='point':
                for scr in [0,10,20]:
                    one('pt0_'+str(scr),kind,beta=0,scr=scr,wide=scr==10)
                    one('pt_'+str(scr),kind,scr=scr,wide=scr==10)
            else:
                one(key,kind,wide=True)
            for alt in MODELS[1:]:
                one(key+'_'+alt,kind,model=alt,wide=True)
        for b in (.05,.1,.2,.4):
            for sign in (1,-1):
                if b*sign!=.2:one('amp_'+str(sign*b),beta=sign*b)
        one('quarter',phase=np.pi/2)
        for name,z in [('short',6.75),('mean_null',bank.znull),('slope_null',bank.zslope),('long',32.25)]:
            one(name,z=z)
            result[name]['physical']=bank.parameters(z,.2)
        qa['linearity']={}
        def amp(beta):
            return values['patch' if beta==.2 else 'amp_'+str(beta)]
        for b in (.05,.1,.2,.4):
            odd=(amp(b)-amp(-b))/2
            even=(amp(b)+amp(-b))/2
            reference=(amp(.2)-amp(-.2))*(b/.4)
            qa['linearity'][str(b)]=dict(odd_rms_mm=float(np.linalg.norm(odd)*1000/np.sqrt(N)),
                                        even_fraction=w.rel(even,odd),odd_discrepancy=w.rel(odd-reference,reference))
        p=matrices['patch']
        q=matrices['quarter']
        qa['phase_turn']=dict(relative_error=w.rel(q+1j*p,p),
                              component_phase_change=np.angle(q*p.conj()).tolist())
    qa['twins']=series_tests
    qa['max_direct_look_error']=max(row['max_direct_look_error'] for row in result.values())
    qa['unmodulated']=scores(trace(raw[ix],fixed,info['spacing']),info,ix,13.25)[0]
    return dict(case=case,bank=tag,site=idx,qa=qa,trials=result),matrices


def interbank(a,b,entry):
    joint={}
    p=entry['G']['qa']['inputs']['processing_Hz']
    for name,v in a.items():
        row=entry['G']['trials'][name]
        label=row['label']
        lag=label*entry['G']['qa']['inputs']['delta']*p/entry['G']['qa']['scale']
        theory=float(np.sin(np.pi*88.57*lag/p)/np.sin(np.pi*2*lag/p))
        second=b[name]
        norms=(np.linalg.norm(v),np.linalg.norm(second))
        ratio=w.scalar(norms[1]/norms[0]) if norms[0]>1e-18 else None
        rec=dict(ideal_ratio=theory,measured_ratio=ratio,
                 residual_relative_to_observed=w.rel(second-theory*v,second) if ratio is not None else None)
        if ratio is not None:
            rec['component_relative_phases_rad']=np.angle(second*v.conj()).tolist()
        for gate in ('positive','ellipse'):
            rows=[x['trials'][name]['response']['center'][gate] for x in entry.values()]
            common=np.bitwise_and(*[np.frombuffer(bytes.fromhex(x['bits']),dtype=np.uint8) for x in rows])
            rec[gate]=dict(counts=[x['recovered'] for x in rows],passes=all(x['passes'] for x in rows),
                           common_starts=int(np.unpackbits(common).sum()))
        joint[name]=rec
    return joint

def source_digest():
    names=('injection_plan.json','injection_field.py','injection.py','sweep.py','tracking.py','focus.py',
           'precision.py','precision_map.py','x50.py','design.json','sweep_design.json')
    return {name:record(w.HERE/name) for name in names}


def save(path,row):
    content=(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n').encode()
    tmp=path.with_suffix('.building')
    with tmp.open('wb') as f:
        f.write(content)
    assert not path.exists()
    tmp.replace(path)
    print('saved',path.name,hashlib.sha256(content).hexdigest(),flush=True)


def run(args):
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    suffix='_check' if args.quick else ''
    source=source_digest()
    if args.quick:
        assert args.cases==['c1']
    sc=x50.scene(args.iceye,not args.quick)
    try:
        for case in args.cases:
            pending=[]
            for idx in ([139,111] if case=='raw' else [139]):
                target=out/(case+str(idx)+suffix+'.json')
                if target.exists():
                    obj=json.loads(target.read_text())
                    assert obj['source']==source
                    print('cached',target.name,record(target),flush=True)
                else:pending.append((idx,target))
            if not pending:continue
            if case=='raw' and not args.quick:
                for ctrl in ('c1','c2','noise'):
                    assert json.loads((out/(ctrl+'139.json')).read_text())['source']==source
            offset={'c1':-2100,'c2':-1300}.get(case,0)
            pts=x50.locations(sc,offset)
            d,lo,qa=sweep.field(sc,case,pts)
            for idx,target in pending:
                entry={}
                res={}
                for bank in BANKS:
                    cache=out/(case+str(idx)+'_'+bank+suffix+'.npz')
                    if cache.is_file():
                        z=np.load(cache,allow_pickle=False)
                        assert json.loads(str(z['source']))==source
                        entry[bank]=json.loads(str(z['entry']))
                        res[bank]={name:z['matrix'][i] for i,name in enumerate(entry[bank]['trials'])}
                        z.close()
                    else:
                        entry[bank],res[bank]=eval_bank(sc,args.fine,case,bank,d,lo,idx,args.quick)
                        assert list(res[bank])==list(entry[bank]['trials']) and source==source_digest()
                        tmp=cache.with_suffix('.building.npz')
                        np.savez(tmp,source=json.dumps(source),entry=json.dumps(entry[bank],allow_nan=False),matrix=np.stack(list(res[bank].values())))
                        tmp.replace(cache)
                summary=interbank(res['G'],res['F'],entry)
                save(target,dict(source=source,plan=PLAN['registry'],case=case,site=idx,
                     definitions=dict(quantiles=[0,10,50,90,100],bits='Hex array. First 402 flags, most significant bit first.',run_columns=['best_positive','best_ellipse','rounded_label','exact_label'],
                           wins='Each gap separately requires 322 out of 402 starts. Starts need not coincide. Counts are not independent.',
                           null='The mean and slope null labels refer to ideal functionals, not to this tracker.',
                           pt0='Unmodulated point relative to the starting data. Higher rows compare each modulated point with its own stationary control.',
                           raw='Change applied with no baseline subtraction.', response='Difference from the same field without the imposed oscillation.'),
                     banks=entry,paired=summary))
            del d
    finally:
        sc.f.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('iceye','fine','out'):
        ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--cases',nargs='+',choices=PLAN['settings']['cases'],default=PLAN['settings']['cases'])
    ap.add_argument('--quick',action='store_true',help='Plumbing checks on c1 only.')
    run(ap.parse_args())

