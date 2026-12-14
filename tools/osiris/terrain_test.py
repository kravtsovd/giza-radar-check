"""Sensitivity of an ICEYE line measurement to the actual terrain and shaft registration.
Plan https://github.com/kravtsovd/giza-radar-check/issues/38#issuecomment-7691699349
See design.json, sweep_design.json and terrain_lines.json. Use the original ICEYE product.
The height profiles refer to the exterior surface. Three-dimensional positions of the
inside edges and the ground motion source are not observed by this test.
"""
import argparse,hashlib,json,time
from pathlib import Path
import x50 as g
from x50 import np
import sweep
import tracking
import flank_test as a
import extend_line as e
import line_extent as l
import level_transfer as z

PLAN="https://github.com/kravtsovd/giza-radar-check/issues/38#issuecomment-7691699349"
HERE=Path(__file__).resolve().parent
HEIGHTS=HERE/'terrain_lines.json'
PROFILE_SHA='389e57f398708cb7effc39ae3dbc4fa2ce782ae0f6a4f3bc7caa22dc2f1eb20f'
PRIOR="https://github.com/kravtsovd/giza-radar-check/issues/38#issuecomment-7687689760"
BINS=850
LABELS=('chord','0','-1.74','-11.5','-10','-5','5','10')
RULES={'r66':'spatial','sign':'signed-component'}
GATES=(5,10)
MARKERS=(0,120,137,140,141,142,143,144,145,147,148,249)

def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def normal():
    phi,lam=np.radians(g.LINE[0,:2])
    u=np.array([np.cos(phi)*np.cos(lam),np.cos(phi)*np.sin(lam),np.sin(phi)])
    return g.unit(np.cross(u,np.diff(g.xyz(g.LINE[:,:3]),axis=0)[0]))

def coordinates(sc,k,label,h,north):
    # subtract the RPC at the same chord step, preserving the authors' nominal image line exactly.
    base=g.line(g.xyz(g.LINE[:,:3]),k,g.G['line_m'])
    x=g.line(g.LINE[:,3:],k,g.G['line_m'])
    llh=g.geodetic(base)
    rpc=lambda points:sc.rpc(points)[:,::-1]
    if label!='chord':
        target=g.geodetic(base+float(label)*north)
        target[:,2]=np.interp(k,np.arange(250),h)
        x=x+(rpc(target)-rpc(llh))
        llh=target
    return x,llh

def placement(sc):
    g.check(HEIGHTS,PROFILE_SHA)
    profiles=json.loads(HEIGHTS.read_text())['offset_north_m']
    north=normal()
    u=np.arange(250)
    ref=np.linspace(0,148,10)
    original=g.locations(sc)
    az=g.unit(np.cross(g.xyz(g.ORIGIN+[0,0,1])-g.xyz(g.ORIGIN),np.diff(g.xyz(g.LINE[:,:3]),axis=0)[0]))
    records={}
    for name in LABELS:
        h=None if name=='chord' else np.asarray(profiles[name])[:,0]
        target,llh=coordinates(sc,u,name,h,north)
        origins,geo=coordinates(sc,ref,name,h,north)
        rpc=lambda v:sc.rpc(g.geodetic(v))[:,::-1]
        mid=g.xyz(geo)
        f1=np.vstack([origins+(rpc(mid+d*az)-rpc(mid)) for d in [5,-5]])
        r66=np.vstack([origins-[66,0],origins+[66,0]])
        p=np.rint(np.vstack([target,r66,f1])).astype(int)
        if name=='chord':
            np.testing.assert_array_equal(p[:250],e.locations(sc)[:250])
            np.testing.assert_array_equal(p[250:270],a.centers(original,'r66'))
            np.testing.assert_array_equal(p[270:],original[-20:])
        records[name]=dict(coords=p,geo=llh,float_target=target)
    s,_=l.geometry(sc,records['chord']['coords'])
    s[:149]=g.scale(sc)
    return records,s

def overlap(targets,refs):
    out=a.overlap(targets,refs)
    for w,h in ((128,128),(24,32)):
        v=np.prod(np.maximum(0,np.array([w,h])-abs(targets[:,None,:]-refs[None,:,:])),axis=-1)/(w*h)
        out[f'{w}x{h}'].update(targets_of_250=int((v.max(1)>0).sum()),
            targets_of_29_at_site=int((v[120:149].max(1)>0).sum()),max_fraction_at_site=float(v[120:149].max()),
            max_fraction_all_250=float(v.max()),same_center_pairs_250=int((v==1).sum()))
    return out

def geometry(rows,scale):
    report={}
    pos=rows['chord']['coords']
    for tag,r in rows.items():
        xy=r['coords']
        delta=xy[:250]-pos[:250]
        report[tag]=dict(targets_azimuth_range=xy[:250].tolist(),references_azimuth_range=xy[250:].tolist(),
            delta_min=delta.min(0).tolist(),delta_max=delta.max(0).tolist(),
            equal_to_chord=int((delta==0).all(1).sum()),P143=xy[143].tolist(),
            markers=[dict(P=i,lat_lon_hae=r['geo'][i].tolist(),projected=r['float_target'][i].tolist(),
                         pixel=xy[i].tolist(),scale=float(scale[i])) for i in MARKERS])
    return report

def unique(rows):
    seen={}
    lines={}
    for name,v in rows.items():
        lines[name]=np.array([seen.setdefault(tuple(pt),len(seen))for pt in v['coords']])
    pts=np.array(list(seen))
    for name,v in rows.items():np.testing.assert_array_equal(pts[lines[name]],v['coords'])
    return pts,lines

def recheck(info,X,points,quick):
    # Repeat a mismatch batch over its entire tracks, keeping both estimators.
    changed=[]
    for i,pt in enumerate(points):
        sides=[sweep.Looks(pt,info['lo'],f,spec,info['prf'],BINS) for f,spec in zip(info['first'],X)]
        for j in range(0,sweep.N,32):
            n=min(32,sweep.N-j)
            fields=np.concatenate([q.block(j,n)for q in sides])
            slow=tracking.register(fields,n,True)
            err=abs(slow[:,:2]-quick[i,j:j+n,:2]).max(1)
            for k in np.flatnonzero(err>1e-8):
                changed.append([i,int(j+k),float(err[k]),slow[k].tolist()])
    return changed

def measure(args,sc,rows):
    start=time.monotonic()
    pts,ids=unique(rows)
    prop=sc.properties
    prf=float(prop["iceye:processing_prf"])
    first=-850.-(BINS-1)/2+np.array([-l.R,l.R])/2
    lo,banks,verify=e.spectra(args,sc,pts,prf,first-e.EXTRA)
    X=[v[e.EXTRA:-e.EXTRA] for v in banks]
    assert all(len(v)==BINS+sweep.N-1 for v in X)
    key=[a.sha(pts),a.sha(first),str(prf),str(lo)]+[a.sha(x) for x in X]
    key+= [sha(HERE/name) for name in ('x50.py','sweep.py','tracking.py','extend_line.py')]
    code=hashlib.sha256('\n'.join(key).encode()).hexdigest()
    raw=[]
    report=[]
    changes=[]
    for j in range(0,len(pts),32):
        pick=pts[j:j+32]
        file=args.work/f'terrain_{j:04}.npz'
        if not file.exists():
            info=dict(pts=pick,lo=lo,first=first,prf=prf)
            x,q=sweep.trace(info,X,l.R,BINS)
            assert np.isfinite(x).all()
            alt=recheck(info,X,pick,x)if q['grid_disagreements']else []
            assert (not alt)==(not q['grid_disagreements'])
            tmp=file.with_suffix('.pending.npz')
            np.savez_compressed(tmp,pts=pick,raw=x,qa=json.dumps(q),alt=json.dumps(alt),stamp=code)
            tmp.replace(file)
        f=l.read(file)
        assert str(f['stamp'])==code and np.array_equal(f['pts'],pick)
        assert f['raw'].shape==(len(pick),sweep.N,5)and np.isfinite(f['raw']).all()
        q=json.loads(str(f['qa']))
        assert q['max_direct_look_error']<1.e-10
        report.append(dict(start=j,n=len(pick),**q))
        changes.extend([[i+j,y,err,v] for i,y,err,v in json.loads(str(f['alt']))])
        raw.append(f['raw'])
        print('sample',j+len(pick),len(pts),round(time.monotonic()-start,1),len(changes),flush=True)
    x=np.concatenate(raw)
    record=dict(unique_points=len(pts),coordinates_sha=a.sha(pts),data_sha=a.sha(x),
        bank_error=[v['max_direct_error']for v in verify.values()],gap=l.R,prf=prf,first=first.tolist(),low=lo,
        core_checks=sum(v['grid_checks']for v in report),core_disagreements=sum(v['grid_disagreements']for v in report),
        direct_max=max(v['max_direct_look_error']for v in report),batches=report,
        changed_rows=[dict(az_rg=pts[i].tolist(),pair=y,max_delta_px=err,nominal=x[i,y].tolist(),alternate=v)
                     for i,y,err,v in changes])
    return ids,x,changes,record

def inspect_map(m):
    r=l.report(m)
    b=z.shapes(m,r['shapes'])
    p,d,_=r['global_peak']
    r['local']=bool(p is not None and 139<=p<=147 and 9.4<=d<=11.9)
    for tag,shape in r['shapes'].items():
        u=b[tag]
        shape['both']=u['both']['fixed']
        shape['rivals']={side:{test:stat['rivals'] for test,stat in u[side].items()}
                         for side in ('place','depth')}
    r['all_deeper']=set(('2','3','23')).issubset(r['shapes']['B']['both'])
    r['shallow']=r['shapes']['B']['levels'][0]
    return r

def evaluate(rows,s,dt,spacing,ids,tracks,args,tag):
    refs={'r66':slice(250,270),'sign':slice(270,290)}
    out={}
    for label in LABELS:
        here=tracks[ids[label][:250]]
        total={}
        for loc in ('fixed','moved'):
            source='chord' if loc=='fixed' else label
            for ref,mode in RULES.items():
                if label=='chord' and loc=='moved':
                    total[loc+'_'+ref]=total['fixed_'+ref]
                    continue
                sel=refs[ref]
                refraw=tracks[ids[source][sel]]
                corr=a.common(a.refs_array(refraw),spacing,mode)
                y=a.complex_m(here[:,:,:2]-corr,spacing)
                file=args.work/f'view_{label}_{loc}_{ref}_{tag}.npz'
                maps,err=a.get_maps(y,s,dt,file)
                val=dict(trace=a.sha(y),ref=a.sha(corr),max_direct_fit_error=err,
                         open_map=a.sha(maps['b0.3']),
                         overlap=overlap(rows[label]['coords'][:250],rows[source]['coords'][sel]),gates={})
                for gate in GATES:
                    v=maps['b0.3_p'+str(gate)]
                    np.testing.assert_array_equal(v,l.focus.support(maps['b0.3'],gate))
                    val['gates'][str(gate)]=inspect_map(v)
                total[loc+'_'+ref]=val
            if 'fixed_r66' in total:
                print(tag,label,loc,[v['gates']['5']['global_peak']for k,v in total.items()if k.startswith(loc)],flush=True)
        out[label]=total
    return out

def interpret(out):
    def get(label,name,L):return out[label][name]['gates'][str(L)]
    trials=[(k,L)for k in out['chord'] for L in GATES]
    fixed=[(k,L)for k,L in trials if k.startswith('fixed')]
    summary={}
    for label in LABELS:
        rows=[get(label,k,L)for k,L in trials]
        summary[label]=dict(fixed_broad=sum(get(label,k,L)['broad']for k,L in fixed),
             fixed_local=sum(get(label,k,L)['local']for k,L in fixed),
             all_broad=sum(row['broad']for row in rows),all_local=sum(row['local']for row in rows),
             original_B=sum(row['shapes']['B']['strong']for row in rows),
             all_deeper=sum(row['all_deeper']for row in rows),
             passes={k:sum(k in v['shapes']['B']['both'] for v in rows)for k in ('2','3','23','balanced')},
             shallow=[row['shallow']for row in rows])
    decisions={}
    for test,other in [('-1.74','-11.5'),('-11.5','-1.74')]:
        margins={label:[get(test,k,L)['shallow']-get(label,k,L)['shallow'] for k,L in trials]
                 for label in (other,'0','5','10')}
        success=sum(min(col[i] for col in margins.values())>z.EPS for i in range(8))
        decisions[test]=dict(margins=margins,beats_all=success,preferred=success==8,
                              depth=bool(success==8 and summary[test]['all_deeper']==8))
    return dict(order=trials,counts=summary,center_broad=summary['0']['fixed_broad']==4,
                center_local=summary['0']['fixed_local']==4,decisions=decisions,
                depth=any(r['depth']for r in decisions.values()))

def compare(out,path):
    previous=json.loads(path.read_text())['variants']['same']
    checks={}
    for key in RULES:
        for L in ('5','10'):
            x=previous[key]['gates'][L]['extended']
            y=out['chord']['fixed_'+key]['gates'][L]
            fields=['broad','exact','disjoint_rivals','winners','all_rivals']
            checks[key+'_'+L]=dict(max_mass_error=float(np.max(abs(np.array(x['profile'])-y['profile']))),
                same_position_depth=x['global_peak'][:2]==y['global_peak'][:2],same_comparisons=all(x[k]==y[k]for k in fields),
                change_at_peak=y['global_peak'][2]-x['global_peak'][2])
    return checks

def run(args):
    args.work.mkdir(parents=True,exist_ok=True)
    sc=g.scene(args.iceye,verify=not args.preview)
    try:
        rows,scale=placement(sc)
        dt=float(sc.T/sc.properties['iceye:processing_bandwidth_azimuth'])
        spacing=sc.spacing[::-1]
        geo=geometry(rows,scale)
        if args.preview:
            print([(label,v['P143']) for label,v in geo.items()])
            return
        ids,raw,changes,check=measure(args,sc,rows)
    finally:
        sc.f.close()
    result=dict(plan=PLAN,prior=PRIOR,scene=g.DESIGN['scene'],source=g.DESIGN['sha256'],
        method='Recompute chord and seven displaced lines. Endpoints as nominal. Apply relative RPC displacements with the exterior ellipsoid heights. Fixed references stay on the chord. Moved references follow the line. The two labels refer to the same bank on the chord. Surface offsets positive north. Use the scale of the corresponding chord step. Each strip, shift, overlap and gate reuses the same acquisition.',
        quality='Compare the final rolling look with direct evaluation at every location. Compare the first 32 pairs of every eighth location against the slower search on both grids. If any disagree, repeat all 1701 pairs in the corresponding 32-location batch using the slow search. Propagate every mismatch into alternative maps without selecting on the outcome.',
        fields='Index 0 is the first line sample P0. Core and full overlap counts without suffix apply to P0-148. The suffix 250 means P0-249. Rival counts include ties and exclude the target. all_deeper requires levels two and three jointly and separately. The global peak uses the 1-50 m labels. No claim of surveyed depths from the radar.',
        terrain_sha=PROFILE_SHA,dt=dt,spacing=spacing.tolist(),geometry=geo,quality_checks=check)
    for tag in (['nominal','alternative']if changes else ['nominal']):
        if tag=='alternative':
            for i,j,_,x in changes:raw[i,j]=x
        maps=evaluate(rows,scale,dt,spacing,ids,raw,args,tag)
        outcome=interpret(maps)
        result[tag]=dict(outcome=outcome,maps=maps,baseline_compare=compare(maps,args.prior) if args.prior else None)
        a.write(args.output,result)
        print(tag,'center',outcome['center_broad'],outcome['center_local'],'depth',outcome['depth'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--iceye',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prior',type=Path,help='Earlier line_extent.json, for a separate chord comparison')
    p.add_argument('--preview',action='store_true',help='Check positions only. Does not verify product digests.')
    run(p.parse_args())

