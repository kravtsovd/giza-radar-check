"""Trace the optical wall-position diagnostic, including a failed legacy grid cross-check.
https://github.com/kravtsovd/giza-radar-check/issues/35#issuecomment-7690919664
The blind submission and its source files are unchanged. This module only handles the second map.
"""
from pathlib import Path
import json, argparse, fcntl, hashlib, time
import numpy as np
import south_measure as m
from south_measure import c,s,forecast,require,load,digest
import south_score as audit
from sweep import Looks,tracking
from scipy import fft

PLAN='https://github.com/kravtsovd/giza-radar-check/issues/35#issuecomment-7690919664'
DATES=s.DATES
HERE=Path(__file__).resolve()
def same(a,b,eps=1e-8):
    return np.max(np.abs(np.array(a)-np.array(b)))<eps

def coordinates(row,n,points):
    marks=[]
    for address in np.flatnonzero((points==row).all(axis=1)):
        block,slot=divmod(int(address),35)
        site,shaft=divmod(block,n)
        marks.append(dict(site=s.SITES[site],shaft_index=shaft,slot=slot,ref=slot>=15))
    return marks

# the narrower final search can miss the maximum when the coarse grid lands near a boundary.
def value(cross,lag):
    a,b=cross.shape
    fr=np.arange(a);fr[fr>=(a+1)//2]-=a
    fc=np.arange(b);fc[fc>=(b+1)//2]-=b
    return float(abs(np.sum(cross*np.exp(2j*np.pi*(fr[:,None]*lag[0]/a+fc*lag[1]/b)))))

def square(cross,pos,step,radius):
    r,c=cross.shape
    x=(np.arange(-radius,radius+1)*step)[:,None]+np.asarray(pos)[None]
    E=np.exp(2j*np.pi*np.outer(x[:,0],np.fft.fftfreq(r)))
    F=np.exp(2j*np.pi*np.outer(np.fft.fftfreq(c),x[:,1]))
    with np.errstate(all='ignore'):vv=np.abs(E@cross@F)
    assert np.isfinite(vv).all()
    a,b=np.unravel_index(vv.argmax(),vv.shape)
    lag=[float(x[a,0]),float(x[b,1])]
    score=value(cross,lag)
    np.testing.assert_allclose(vv[a,b],score,rtol=1e-12)
    other=np.partition(vv.ravel(),-2)[-2]
    return dict(step_px=step,center=np.asarray(pos),choices=vv.size,best=lag,
        score=score,margin_fraction=(score-other)/score,edge=bool(max(abs(a-radius),abs(b-radius))==radius))

def coarse_pixel(cross):
    size=np.array(cross.shape)
    peak=np.unravel_index(abs(np.fft.ifft2(cross)).argmax(),size)
    return (np.array(peak)+size//2)%size-size//2

def fine_search(first,second,v):
    d=v[3:5]
    r,c=first.shape
    u=np.fft.fftfreq(r)[:,None]
    w=np.fft.fftfreq(c)
    late=np.fft.ifft2(np.fft.fft2(second)*np.exp(2j*np.pi*(d[0]*u+d[1]*w)))
    early=first[52:76,48:80]
    late=late[52:76,48:80]
    p=np.fft.fft2(late)*np.fft.fft2(early).conj()
    loc=coarse_pixel(p)
    path=[]
    for step in [.1,.01,.001,.0001]:
        branch=square(p,loc,step,10)
        path.append(branch)
        loc=branch['best']
    coh=value(p,v[:2]-d)/(early.size*np.linalg.norm(early)*np.linalg.norm(late))
    assert abs(coh-v[2])<1e-10
    last=square(p,v[:2]-d,.0001,5)
    return dict(coarse_shift=d,residual=v[:2]-d,total=v[:2],coherence=coh,
        hierarchical=path,local=last,matches_hierarchy=same(loc,v[:2]-d),local_peak=same(last['best'],v[:2]-d))

def brute(pair,left,right,fast,slow):
    a=np.fft.fft2(left)
    b=np.fft.fft2(right)
    cross=b*a.conj()
    base=coarse_pixel(cross)
    st=square(cross,base,.1,10)
    half=square(cross,st['best'],.01,10)
    full=square(cross,base,.01,100)
    assert same(half['best'],slow[3:5])
    vf=value(cross,fast[3:5]);vs=value(cross,slow[3:5])
    u=fine_search(left,right,fast)
    v=fine_search(left,right,slow)
    good=bool(same(full['best'],fast[3:5]) and not full['edge'] and u['local_peak'] and v['local_peak']
              and u['matches_hierarchy'] and v['matches_hierarchy'])
    return dict(index=pair,first=st,restricted=half,exhaustive=full,fast=u,checker=v,
        coarse_gain_fraction=(vf-vs)/vs,verified=good)

def retrace(info,X,pt,old,limit=s.N,include_all=False):
    sides=[Looks(pt,info['lo'],f,h,info['prf'],s.radar.BINS) for f,h in zip(info['first'],X)]
    exact=[]
    inspected=[]
    changes=[]
    for j in range(0,limit,32):
        n=min(32,limit-j)
        fields=np.concatenate([side.block(j,n) for side in sides])
        fast=tracking.register(fields,gap=n)
        legacy=tracking.register(fields,gap=n,force_grid=True)
        assert same(fast,old[j:j+n])
        exact.append(legacy)
        diff=np.max(abs(fast[:,:2]-legacy[:,:2]),axis=1)
        for idx in np.flatnonzero(diff>1.e-8):
            k=int(idx)
            changes.append(dict(pair=j+k,error_px=diff[k],fast=fast[k],legacy=legacy[k]))
            if include_all or j==0:inspected.append(brute(j+k,fields[k],fields[n+k],fast[k],legacy[k]))
    ans=np.vstack(exact)
    return ans,dict(pixel=pt,count=limit,changed=changes,full_checks=inspected,
                    sampled=sum(x['pair']<32 for x in changes),
                    largest_px=float(np.max(abs(ans[:,:2]-old[:limit,:2]))))

def complete(shelf,sc,geom,bid):
    f=shelf/'fourier.json'
    if f.exists():
        h=load(f)
        require(h['batch']==bid,'Wrong scene')
        for k,v in h['files'].items():s.check(shelf/k,v)
    else:require(not list(shelf.glob('fourier_*.*')),'Unsealed Fourier data')
    info,X,err=s.radar.transforms(shelf,sc,geom,s.GAP,bid)
    if not f.exists():s.fixed_json(f,dict(batch=bid,files={p.name:digest(p) for p in sorted(shelf.glob('fourier_*.*'))}))
    require(max(err.values())<1e-8,'Direct transform failed')
    used,inv=np.unique(geom['pts'],axis=0,return_inverse=True)
    info['pts']=used
    assert np.array_equal(used[inv.ravel()],geom['pts'])
    return info,X,err,inv.ravel()

def gather(shelf,sc,geom,bid,n):
    info,X,err,inv=complete(shelf,sc,geom,bid)
    pts=info['pts']
    raw=np.empty((len(pts),s.N,5))
    qa=[];records=[];changes={}
    for start in range(0,len(pts),32):
        sl=slice(start,start+32)
        p=shelf/f'part_{start:05d}.npz'
        if not p.exists():
            data,b=s.sweep.trace(info,X,s.GAP,s.radar.BINS,subset=sl)
            del b['mean_coherence'],b['cluster_mean_coherence']
            s.save_npz(p,signature=bid,points=pts[sl],raw=data,qa=json.dumps(b))
        require(s.locked(shelf,p.with_suffix('.sha256').name)==digest(p),'Part hash')
        with np.load(p,allow_pickle=False) as f:
            require(str(f['signature'])==bid and np.array_equal(f['points'],pts[sl]),'Changed part')
            raw[sl]=f['raw']
            b=json.loads(str(f['qa']))
        qa.append(b)
        count=b['grid_disagreements']
        require(b['grid_checks']==32*len(pts[sl][::8]),'Sample size')
        if count:
            for idx in range(start,min(start+32,len(pts)),8):
                _,quick=retrace(info,X,pts[idx],raw[idx],32)
                if quick['sampled']:
                    new,r=retrace(info,X,pts[idx],raw[idx],include_all=True)
                    assert r['sampled']==quick['sampled']
                    slots=coordinates(pts[idx],n,geom['pts'])
                    count-=r['sampled']
                    records.append(dict(index=idx,uses=slots,**r))
                    changes[idx]=new
            require(count==0,'Changed sample count')
    require(np.isfinite(raw).all(),'Invalid shifts')
    nominal=raw[inv].reshape(3,n,35,s.N,5)
    for idx,new in changes.items():raw[idx]=new
    secondary=raw[inv].reshape(nominal.shape)
    trials=[pair for r in records for pair in r['full_checks']]
    report=dict(plan=PLAN,signature=bid,files_verified=True,date=shelf.name,n=n,measurements=len(inv),unique_pixels=len(pts),
        center_overlaps=s.site_pair_counts(geom['pts'],n),median_coherence=np.median(nominal[...,2],axis=(1,2,3)),
        direct_dft_error=err,grid_checks=sum(q['grid_checks'] for q in qa),
        grid_disagreements=sum(q['grid_disagreements'] for q in qa),max_direct_look_error=max(q['max_direct_look_error'] for q in qa),
        grid_max_error_px=max(q['grid_max_error_px'] for q in qa),affected=records,expanded_checks=len(trials),
        failed_expanded_checks=sum(not p['verified'] for p in trials))
    return nominal,secondary,report

def measure(a,rows,points,tag,day):
    w=a.work
    shelf=w/day
    shelf.mkdir(exist_ok=True)
    bid=s.fingerprint(s.code_id(),tag,day,hashlib.sha256(points.astype('<f8').tobytes()).hexdigest())
    path=w/(day+'.npz')
    alternate=shelf/'other_tracker.npz'
    if not path.exists():
        with s.scene(a.root,day,verify=True) as sc:
            geom=s.locate.mapping(sc,points)
            nominal,secondary,report=gather(shelf,sc,geom,bid,len(rows))
            s.fixed_json(shelf/'audit.json',report)
            require(report['failed_expanded_checks']==0,'Flat grid did not confirm nominal estimate')
            if report['grid_disagreements']:
                if not alternate.exists():
                    s.save_npz(alternate,signature=bid,raw=secondary)
                with np.load(alternate,allow_pickle=False) as z:
                    assert np.array_equal(secondary,z['raw']) and str(z['signature'])==bid
            s.save_npz(path,signature=bid,ids=[x['id'] for x in rows],raw=nominal,points=geom['pts'],
                spacing=geom['spacing'],scale=geom['scale_per_m'].reshape(3,-1,35),dt=geom['dt'])
    require(s.locked(w,day+'.sha256')==digest(path),'Input hash')
    with np.load(path,allow_pickle=False) as g:
        require(str(g['signature'])==bid and [x['id'] for x in rows]==g['ids'].tolist(),'Address mismatch')
    rep=load(shelf/'audit.json')
    require(rep['signature']==bid,'Audit mismatch')
    validate(rep,len(rows),day)
    return bid,rep

def validate(h,n,d):
    require(h['files_verified'] and h['n']==n and h['date']==d and h['measurements']==105*n and
        h['grid_checks']>0 and h['max_direct_look_error']<1.e-10 and max(h['direct_dft_error'].values())<1.e-8,'Audit incomplete')
    if h['grid_disagreements']:
        require(h['plan']==PLAN and h['failed_expanded_checks']==0 and
            h['expanded_checks']>=h['grid_disagreements']==sum(a['sampled'] for a in h['affected']),'Expanded check missing')
        for group in h['affected']:
            require(group['count']==s.N and len(group['full_checks'])==len(group['changed']),'Rerun incomplete')
            for pair in group['full_checks']:
                u=pair['exhaustive']
                require(pair['verified'] and not u['edge'] and u['choices']==40401 and
                   same(pair['fast']['coarse_shift'],u['best']) and u['margin_fraction']>0,'Expanded check failed')
                for test in ('checker','fast'):
                    x=pair[test]
                    require(x['matches_hierarchy'] and x['local_peak'] and same(x['local']['best'],x['residual']),'Fine grid failed')

def switched(w,rows,d,fast):
    p=w/d/'other_tracker.npz'
    require(s.locked(p.parent,p.with_suffix('.sha256').name)==digest(p),'Changed rerun')
    out={};deltas=[]
    with np.load(w/(d+'.npz'),allow_pickle=False)as x,np.load(p,allow_pickle=False)as z:
        assert str(z['signature'])==str(x['signature'])
        raw=x['raw'];slow=z['raw']
        for j,site in enumerate(s.SITES):
            if same(raw[j],slow[j]):
                out[site]=fast[site]
                continue
            out[site],_=s.curves_for_date(rows,d,slow[j],x['scale'][j],x['spacing'],float(x['dt']))
            for i,r in enumerate(rows):
                if same(raw[j,i],slow[j,i]):continue
                y1,y2=[s.predict.focus.correct(dict(raw=u[j,i],spacing=x['spacing'])) for u in (raw,slow)]
                deltas.append(dict(site=site,id=r['id'],max_series_change_mm=1000*np.max(abs(y2-y1)),
                    n_changed=int((np.max(abs(y2-y1),axis=0)>1.e-14).sum()),
                    max_change={k:float(np.max(abs(out[site][k][i]-fast[site][k][i]))) for k in out[site]}))
    return out,deltas

def diff_summary(nom,alt):
    report={}
    for site in s.SITES:
        a=nom['records'][site]
        b=alt['records'][site]
        curves=lambda r:np.stack([v['open_curves'][site] for v in r['distributions']])
        delta=abs(curves(nom)-curves(alt))
        report[site]=dict(largest_curve_change=float(np.max(delta)),changed_profiles=int((np.max(delta,axis=1)>1.e-12).sum()),
            changed_predictions=[dict(nominal=x,secondary=y) for x,y in zip(a,b,strict=True) if x!=y])
    return report

def gather_all(a):
    fields=load(a.receipt)
    rows=m.anonymous(a.targets,fields)
    terrain,levels,points=s.footprint(rows,a.heights)
    manifest=dict(public_plan=m.PAPER,code=m.code(),implementation=s.PREDICTOR,register=fields,ordered_targets=rows)
    w=a.work
    tag=s.fixed_json(w/'locations.json',dict(**manifest,terrain_lat_lon_hae=terrain,dsm_geoid=levels))
    prior=c.train(a.training)
    samples={};changed={};signal={};diffs={}
    for day in DATES:
        sig,rep=measure(a,rows,points,tag,day)
        with forecast.roster_binding(tag):
            assert sig==s.measure(a,day,rows,points)
        print(day,rep['grid_checks'],rep['grid_disagreements'],rep.get('expanded_checks',0),flush=True)
        samples[day]=s.compute(w,rows,day,sig)
        signal[day]=m.added(w,day,samples[day]['center'],rows)
        s.fixed_json(w/day/'open_control.json',dict(date=day,ids=[x['id'] for x in rows],profiles=signal[day]))
        if not rep['grid_disagreements']:changed[day]=samples[day]
        else:changed[day],diffs[day]=switched(w,rows,day,samples[day])
    check=np.median(np.stack([s.predict.normalize(np.asarray(signal[d])) for d in DATES]),axis=0)
    controls=dict(peak_m=[s.predict.guess(x) for x in check],files={d:digest(w/d/'open_control.json') for d in DATES})
    trial=forecast.freeze(rows,samples,prior)
    alt=forecast.freeze(rows,changed,prior)
    other=w/'other_forecast.json'
    summary=diff_summary(trial,alt)
    s.fixed_json(other,dict(plan=PLAN,profile_effects=diffs,comparisons=summary,**alt))
    stamp=s.checksum(other)
    bundle=dict(**manifest,locations_sha256=tag,measurement_audits={d:digest(w/d/'audit.json') for d in DATES},
        profile_files={d:s.checksum(w/(d+'_profiles.npz')) for d in DATES},open_control=controls,
        supplemental_test=dict(plan=PLAN,code_sha256=digest(HERE),secondary_sha256=stamp),**trial)
    path=w/'forecast.json'
    s.fixed_json(path,bundle)
    print('SEALED DIAGNOSTIC',s.checksum(path),stamp,flush=True)

def verify(a):
    w=a.work
    path=w/'forecast.json'
    require(a.expected==digest(path)==c.locked(w,'forecast.sha256'),'Forecast seal changed')
    f=load(path)
    rows=m.anonymous(a.targets,f['register'])
    extra=f['supplemental_test']
    require(extra['plan']==PLAN and extra['code_sha256']==digest(HERE),'Wrong diagnostic')
    require(extra['secondary_sha256']==digest(w/'other_forecast.json')==c.locked(w,'other_forecast.sha256'),'Changed alternative')
    alt=load(w/'other_forecast.json')
    require(rows==f['ordered_targets'] and f['code']==m.code() and f['implementation']==s.PREDICTOR,'Changed enrollment')
    require(f['locations_sha256']==digest(w/'locations.json') and load(w/'locations.json')['ordered_targets']==rows,'Location mismatch')
    require(list(DATES)==f['dates'] and s.Z.tolist()==f['grid_m'],'Axes changed')
    samples={};headers={};checks=[];counts={}
    for d in DATES:
        shelf=w/d
        require(digest(shelf/'audit.json')==f['measurement_audits'][d],'Audit receipt')
        h=load(shelf/'audit.json')
        validate(h,len(rows),d)
        counts[d]={k:h.get(k,0) for k in ['grid_checks','grid_disagreements','expanded_checks','failed_expanded_checks']}
        headers[d]=h['center_overlaps']
        name=d+'_profiles.npz'
        require(digest(w/name)==f['profile_files'][d]==c.locked(w,d+'_profiles.sha256'),'Changed curves')
        with np.load(w/name,allow_pickle=False) as g:
            samples[d]={site:{k:g[site+'_'+k] for k in s.predict.CASES} for site in s.SITES}
        control=shelf/'open_control.json'
        require(digest(control)==f['open_control']['files'][d],'Changed open control')
        q=load(control)
        require(q['date']==d and q['ids']==[u['id'] for u in rows],'Wrong controls')
        checks.append(s.predict.normalize(np.asarray(q['profiles'])))
    opened=[s.predict.guess(v) for v in np.median(np.stack(checks),axis=0)]
    require(opened==f['open_control']['peak_m'],'Control')
    rebuilt=forecast.freeze(rows,samples,c.train(a.training))
    require(rebuilt['records']==f['records'],'Peaks changed')
    for x,y in zip(rebuilt['distributions'],f['distributions'],strict=True):
        require(x['id']==y['id'],'Changed order')
        for k in s.SITES:np.testing.assert_allclose(x['open_curves'][k],y['open_curves'][k],atol=1.e-12,rtol=0)
        for k in audit.v.DISTRIBUTIONS:
            np.testing.assert_allclose(x['models'][k]['mass'],y['models'][k]['mass'],atol=1.e-12,rtol=0)
            require(x['models'][k]['median_m']==y['models'][k]['median_m'],'Median changed')
    assert alt['comparisons']==diff_summary(f,alt)
    return rows,f,alt,opened,headers,counts

def read_scores(a):
    rows,f,alt,opened,headers,counts=verify(a)
    require(a.key and digest(a.key)==f['register']['key.json'],'Wrong field key')
    answers=load(a.key)['answers']
    assert set(answers)=={r['id'][1:] for r in rows}
    labels={}
    for r in rows:
        k=r['id'];b=answers[k[1:]]
        assert 'J'+b['structure_group']==r['building_group']
        labels[k]=float(b['depth_m'])
        assert 0.<labels[k]<float('inf')
    entries=audit.v.individual(rows,f,labels)
    secondary=audit.v.individual(rows,alt,labels)
    targets=s.predict.TUNE[np.arange(len(rows))%4]
    tests=audit.v.e.numbers(opened,targets,np.array([r['building_group'] for r in rows]))[0]
    quality=tests['hits']['3']*5>=4*len(rows)
    def metrics(records):
        q=audit.v.summary(records)
        if not quality:q['decision'].update(association='inconclusive',useful_metres='inconclusive')
        q['decision']['quality']['open_control']=bool(quality)
        return q
    data,receipts=audit.contrast.profile_cube(a.work,len(rows))
    records={r['id']:r for r in entries}
    ordered=[records[r['id']] for r in rows]
    xy=np.array([[r['lat'],r['lon']] for r in rows])
    groups,census=audit.contrast.matrices('south',ordered,data[0],xy)
    return dict(plan=PLAN,forecast_sha256=a.expected,receipt=f['register'],acquisition_overlap=headers,measurement_checks=counts,
        additional_control=tests,field=metrics(entries),secondary_field=metrics(secondary),effects=alt['comparisons'],
        own_vs_reassigned=audit.own_labels(groups),eligibility=census,profile_hashes=receipts,rows=entries,
        limits=['Second position map after answers were opened. Preserve the initial blind result.',
        'The hierarchical grid check failed. A separate expanded calculation and rerun are recorded for each affected point.'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('work','targets'):p.add_argument('--'+k,type=Path,required=True)
    for k in ('receipt','root','heights','key'):p.add_argument('--'+k,type=Path)
    p.add_argument('--training',nargs=2,type=Path,required=True)
    p.add_argument('--expected')
    a=p.parse_args()
    if a.expected:
        if a.key:
            print(json.dumps(read_scores(a),default=s.locate.g.encode,indent=2,ensure_ascii=False,allow_nan=False))
        else:print('verified',a.expected,verify(a)[-1])
    else:
        require(not a.key and a.receipt and a.heights and a.root,'Missing or mixed inputs')
        a.work.mkdir(exist_ok=True,parents=True)
        with (a.work/'measurement.lock').open('a')as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            gather_all(a)

