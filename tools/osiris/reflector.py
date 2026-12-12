"""Move a measured complex patch, without hypothesizing any new cavity.

The observation and prediction were recorded in reflector_design.json.
Adding the DFT of a patch gives precisely the DFT of the modified scene.
This shortcut changes only range columns within the patch. We verify it
against the DFT of the whole modified column at several frequencies.
"""
from x50 import np, json, Path, HERE, check, read_strip, scene
from sweep import bank_inputs, trace, name
from score_line import write
from layers import inverse
from score_sweep import Z50, peak
import focus as f
import argparse

TARGET=(40475,13412)
GAP=88.57
BINS=850
MOVES=(100,200,300,-300,-400)
KEEP=np.arange(120,149)
INDEX=np.arange(120,169)
PI=np.arange(-12,13)
GRID=np.arange(.25,60,.5)

def rotate(x):
    return np.exp(-2j*np.pi*x)

def patch(sc,origin):
    a,r=origin
    full=read_strip(sc,r-12,r+13)
    values=full[a+PI].copy()
    weight=np.cos(np.pi*np.clip((abs(PI)-7)/6,0,1)/2)**2
    return full,values*weight[:,None]*weight[None,:]

def changed(pts,origin,move):
    # Compare the unfiltered chips, before the Doppler split.
    a,r=origin
    if move==0:return np.zeros(len(pts),dtype=int)
    old=(pts[:,0,None]-64<=a+PI)&(a+PI<pts[:,0,None]+64)
    new=np.zeros_like(old) if move is None else (pts[:,0,None]-64<=a+move+PI)&(a+move+PI<pts[:,0,None]+64)
    cols=(pts[:,1,None]-64<=r+PI)&(r+PI<pts[:,1,None]+64)
    return ((old.sum(1)+new.sum(1))*cols.sum(1)).astype(int)

def change_band(info,spectra,origin,complete,part,move):
    a,r=origin
    pos=r-12-info['lo']
    cols=slice(pos,pos+25)
    updated=[]
    errors=[]
    for f0,base in zip(info['first'],spectra):
        freq=(f0+np.arange(len(base)))/info['prf']
        op=rotate(np.outer(freq,a+PI))
        if move is not None:op*=1.-rotate(freq*move)[:,None]
        Y=base.copy()
        Y[:,cols]-=np.einsum('ij,jk->ik',op,part)
        scan=complete[:,12].copy()
        scan[a+PI]-=part[:,12]
        if move is not None:scan[a+move+PI]+=part[:,12]
        k=np.array([0,len(freq)//3,len(freq)-1])
        expect=np.einsum('ij,j->i',rotate(np.outer(freq[k],np.arange(len(scan)))),scan)
        delta=Y[k,pos+12]-expect
        err=float(np.linalg.norm(delta)/np.linalg.norm(expect))
        assert err<1e-8
        errors.append(err)
        updated.append(Y)
    return updated,max(errors)

def action(sc,work):
    with np.load(work/('sweep_'+name('raw',GAP,BINS)+'.npz'),allow_pickle=False) as z:
        orig=z['raw']
    info,X=bank_inputs(sc,'raw',work,GAP,BINS)
    cases=[('unchanged',TARGET,0),('other_range',(TARGET[0],TARGET[1]+250),None),
           ('remove',TARGET,None)]+[(str(i),TARGET,i) for i in MOVES]
    meta={'target':TARGET,'pixel_spacing_m':info['spacing'].tolist()}
    for key,pt,move in cases:
        path=work/f'patch_{key}.npz'
        if path.exists():continue
        complete,part=patch(sc,pt)
        shifts=changed(info['pts'],pt,move)
        Y,err=change_band(info,X,pt,complete,part,move)
        cells=np.flatnonzero(abs(info['pts'][:,1]-pt[1])<=77)
        selected=np.intersect1d(cells,INDEX)
        # Confirm an unchanged main position even if no relevant column is touched.
        if key in ('other_range','unchanged'):selected=np.unique(np.r_[selected,141])
        out=orig.copy()
        print('case',key,len(selected),flush=True)
        qa={}
        if len(selected):
            block,qa=trace(info,Y,GAP,BINS,subset=selected)
            out[selected]=block
        center_delta=float(np.max(abs(orig[KEEP,:,:2]-out[KEEP,:,:2])))
        flank_delta=float(np.max(abs(orig[-20:,:,:2]-out[-20:,:,:2])))
        if key in ('unchanged','other_range'):
            assert center_delta<1e-10
        qa.update(patch_center_az_range=pt,az_move=move,center_shift_change_px=center_delta,
                  flank_shift_change_px=flank_delta,dft_change_check=err,
                  n_chips_overlap_main=int((shifts[KEEP]>0).sum()),n_chips_overlap_flank=int((shifts[-20:]>0).sum()),
                  num_tracked=int(len(selected)),patch_power=float(np.vdot(part,part).real))
        tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,raw=out[INDEX],spacing=info['spacing'],s=info['s'][KEEP],true_dt=info['true_dt'],
                            prf=info['prf'],pts=info['pts'][INDEX],qa=json.dumps(qa))
        tmp.replace(path)
    return meta

def side_diagnostic(x,y,shift):
    field=np.abs(x.astype(float)-y)
    center=np.arange(17,24)
    forecast=shift[center]
    diffs=abs(GRID[None,:]-forecast[:,None])
    mask=diffs<=4
    ctrl=(diffs>=8)&(diffs<=16)
    u,v=field[center][mask].mean(),field[center][ctrl].mean()
    scores=field[center].mean(0)
    use=GRID>=2
    top=GRID[use][np.argmax(scores[use])]
    return dict(near=float(u),sides=float(v),ratio=float(u/v),peak=float(top),
                forecast=float(forecast.mean()),distance_m=float(abs(top-forecast.mean())),
                in_band=int(mask.sum()),control=int(ctrl.sum()),profile=scores.tolist())

def local(m):
    select=m[19:24,(Z50>=10.5)&(Z50<=14.5)]
    return dict(local_max=float(select.max()),mean=float(select.mean()),whole_peak=peak(m,Z50))

def score(work):
    base=json.loads((work/('view_'+name('raw',GAP,BINS)+'.json')).read_text())
    qa={}
    maps={}
    tags=['unchanged','remove','other_range',*map(str,MOVES)]
    with np.load(work/'patch_unchanged.npz',allow_pickle=False) as x:
        ref=f.reference(x['raw'])
    for key in tags:
        with np.load(work/f'patch_{key}.npz',allow_pickle=False) as x:
            run=json.loads(str(x['qa']))
            qa[key]=run
            s,dt=x['s'],float(x['true_dt'])
            rho=s*.0807481657/.0807/float(x['prf'])/dt
            az=x['pts'][:29,0]
            for mode in ('fixed','recomputed'):
                y=f.correct(x,fixed=ref if mode=='fixed' else None)
                bank=maps.setdefault(mode,{})
                if mode=='recomputed' and run['flank_shift_change_px']==0:
                    bank[key]=maps['fixed'][key]
                    continue
                params=dict(ratios=(.3,),positions=(5,10),lambda_m=.0807481657)
                one,_=f.focus(y,s,dt,z=GRID,**params)
                whole,_=f.focus(y,s,dt,z=GRID,w=y.shape[1],**params)
                layered,_=f.focus(y,s,dt,z=Z50,boundary=2.,**params)
                bank[key]=(one,whole,layered)
    result={'checks':qa,'scale_m_per_px':rho.tolist(),'local':{},'moves':{},'tests':{},
            'source_comparison':base['figure_limited']}
    for mode,bank in maps.items():
        L={k:{gate:local(v[2][gate]) for gate in ('open','b0.3_p5','b0.3_p10')} for k,v in bank.items()}
        result['local'][mode]=L
        result['moves'][mode]={}
        for i,measure in enumerate(['sliding','whole']):
            cmp={}
            for move in MOVES:
                candidate=bank[str(move)][i]['open']
                removed=bank['remove'][i]['open']
                shift=abs(TARGET[0]+move-az)*rho
                cmp[str(move)]=dict(side_diagnostic(candidate,removed,shift),
                    two_layer_prediction=float(inverse(shift[17:24]).mean()))
            ratios=sum(v['ratio']>2 for v in cmp.values())
            near=sum(v['distance_m']<=6 for v in cmp.values())
            result['moves'][mode][measure]=dict(above_two=ratios,closer_than_six=near,passes=ratios>=4 and near>=4,cases=cmp)
        before=L['unchanged']['open']['local_max']
        after=L['remove']['open']['local_max']
        same=base['figure_limited']['all_within_limits']
        assert np.isclose(L['unchanged']['b0.3_p5']['whole_peak'][2],base['local_gates']['5']['peak'][2])
        result['tests'][mode]=dict(moving_rule=result['moves'][mode]['sliding']['passes'],
            max_before=before,max_after=after,proportional_decline=1-after/before,screen_limits=bool(same),
            known_peak_attribution=bool(same and after<=before/2))
        print(mode,result['tests'][mode],flush=True)
        print('moves',[(k,round(v['forecast'],2),v['peak'],round(v['ratio'],2))
              for k,v in result['moves'][mode]['sliding']['cases'].items()],flush=True)
    write(work/'reflector.json',result)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',required=True,type=Path)
    p.add_argument('--iceye',required=True,type=Path)
    args=p.parse_args()
    digest,policy=(HERE/'reflector_design.sha256').read_text().split()
    check(HERE/policy,digest)
    sc=scene(args.iceye)
    try:action(sc,args.work)
    finally:sc.f.close()
    score(args.work)

if __name__=='__main__':main()
