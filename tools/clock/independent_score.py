"""Score the fixed tests for the competing Khafre registrations and the six sites in the drawing.
Sources: independent_plan.json, independent_survey_plan.json, independent_geometry.py and independent_locations.py.
"""
from pathlib import Path
import json
import argparse
import time
import numpy as np
import independent_geometry as geo
import independent_track as track
import independent_image as bp
import independent_locations as loc
from independent_locations import SITE_COUNT,TARGET
from independent_bounds import windows


def geometric_median(y):
    z=np.median(y,axis=0)
    for _ in range(200):
        d=np.linalg.norm(y-z,axis=1)
        close=np.flatnonzero(d<1.e-9)
        if len(close):return y[close[0]]
        v=(y/d[:,None]).sum(0)/(1./d).sum()
        if np.linalg.norm(v-z)<1e-9:return v
        z=v
    return z


def unpack(d,matrix,omit=False):
    # Each group of 15 uses only its matching reference arcs. In particular, the survey uses the survey arcs.
    ind=d['index']
    val=matrix[:,ind,:2].astype(float)
    refs=val[:,-40:].reshape(len(val),2,2,10,2)
    data=val[:,:-40].reshape(len(val),-1,SITE_COUNT,2).transpose(1,2,0,3)
    offsets=np.empty((2,len(val),2))
    for reg in range(2):
        for k,arcs in enumerate(refs[:,reg]):
            offsets[reg,k]=(geometric_median(arcs[0])+geometric_median(arcs[1,:9 if omit and reg else 10]))/2
    idx=np.array([int(x['group']=='survey') for x in d['rows']])
    return (data-offsets[idx,None])*d['meta']['spacing_range_az_m'],offsets


def constrained_best(y,G,z,W):
    # exact no-intercept vector regression, but the denominator is centered as in the cited implementation.
    x=y[...,0][:,None,:]
    r=y[...,1][:,None,:]
    yy=windows(x*x+r*r,W)
    sst=yy-(windows(x,W)**2+windows(r,W)**2)/W
    assert np.isfinite(y).all() and y.shape[:2]==G.shape
    scores=[]
    for j in range(0,len(z),32):
        theta=G[:,None,:]*geo.path_index(z[j:j+32])[None,:,None]
        c,s=np.cos(theta),np.sin(theta)
        a,b,h=windows(c*c,W),windows(s*s,W),windows(c*s,W)
        det=a*b-h*h
        allowed=(det>1e-10*(a+b)**2)&(sst>0.)
        inv=1/np.where(allowed,det,1.)
        def fit(v):
            vc=windows(v*c,W);vs=windows(v*s,W)
            ac=(vc*b-vs*h)*inv
            bs=(vs*a-vc*h)*inv
            return ac,bs,ac*vc+bs*vs
        u,v,p=fit(x)
        l,m,q=fit(r)
        rem=np.maximum(yy-p-q,0.)
        adj=1-rem*(2*W-1)/(2*W-5)/np.where(sst>0,sst,1.)
        # Squared singular values have sum T and product D. With ratio threshold t, D/T^2 > t^2/(1+t^2)^2.
        T=u*u+v*v+l*l+m*m
        good=np.abs(u*m-l*v)>.1/(1+.1**2)*T
        scores.append(np.stack([np.where(allowed&good,adj,-np.inf).max(-1),
                                np.where(allowed,adj,-np.inf).max(-1)]))
    return np.concatenate(scores,axis=-1)


def center_score(best):
    assert best.shape[1]==SITE_COUNT
    positive=best>0
    support=np.lib.stride_tricks.sliding_window_view(positive,8,axis=1).all(axis=-1).any(axis=1)
    return np.where(support,best[:,TARGET],0.)


def local_limit(g,s,b):
    top=0.
    for u in s['pos']:
        G=geo.geometry(g,u,b)['rate']
        top=max(top,np.max(np.abs(np.diff(G))))
    return float(geo.depth(np.pi/top))


def trial_z(info,zlimit,target):
    h=info['height']
    top=min(zlimit,h+300.)
    center=h-target
    if info['group']=='drawing':
        grid=.1+np.round((center-.1)/.5)*.5+8*np.arange(-16,17)
        return grid,grid,16
    num=int(np.floor((top-.1)/.5+1.e-9))+1
    grid=.1+.5*np.arange(num)
    levels=center+8*np.arange(-70,71)
    selected=levels[(levels>=.1)&(levels<=top)]
    ix=int(np.argmin(abs(selected-center)))
    assert abs(selected[ix]-center)<1e-8
    return grid,selected,ix


def response(y,G,idx,info,zlimit,height,W,injection=False):
    grid,levels,j=trial_z(info,zlimit,height)
    goal=info['height']-height
    if injection:
        mag=3*np.sqrt(np.mean(np.sum(y*y,axis=-1),axis=1))
        y=y+mag[:,None,None]*geo.span(G,goal)
    drawing=info['group']=='drawing'
    partner=None
    if drawing:
        partner=geo.partner(G[TARGET],goal)
        u=.1+.5*round((partner-.1)/.5)
        grid=np.r_[grid,max(.1,u)]
    values=center_score(constrained_best(y,G,grid,W))
    case={}
    for a,k in enumerate(['port_gate','no_ellipse_gate']):
        v=values[a]
        if drawing:
            block=v[:-1]
            top=int(block.argmax())
        else:
            block=np.array([v[abs(grid-i)<=2.+1.e-8].max() for i in levels])
            top=int(v.argmax())
        winner=block[j]
        row=dict(target_index=idx,height_target_m=height,depth_nominal_m=goal,score=float(winner),
                 depth_rivals=int(np.count_nonzero(block>=winner)-1),other_levels=len(block)-1,
                 global_height_m=info['height']-grid[top] if v[top]>0 else None,
                 global_score=float(v[top]),rival_max=float(np.delete(block,j).max()))
        if drawing:
            row.update(partner_m=partner,partner_sample_m=grid[-1],partner_score=float(v[-1]),
                       partner_outside_range=bool(grid[-1]>min(zlimit,info['height']+300)))
        if info['shift']==0:
            row['depth_heights_m']=np.round(info['height']-levels,6).tolist()
            row['depth_scores']=block.round(10).tolist()
        case[k]=row
    return case


def evaluate_rows(d,measure,limit,shuffle,subset,diagnostic='main'):
    W=d['b']['W']
    output=[]
    info=d['rows']
    for i in range(0,len(info),5):
        row=info[i]
        group=row['group']
        if group not in subset:continue
        assert [x['shift'] for x in info[i:i+5]]==bp.CFG['displaced']
        levels=[-648.,-1200.] if group=='drawing' else [row['target_m']]
        for height in levels:
            entry=dict(group=group,id=row['id'],height=height,ix=i,cases={})
            tests=['default','shuffle'] if diagnostic=='main' else ['default']
            for test in tests:
                vals=[]
                ii=slice(None) if test=='default' else shuffle
                for a in range(i,i+5):
                    vals.append(response(measure[a][:,ii],d['rate'][a],a,info[a],limit,height,W))
                def compare(r,controls):
                    r['shifted']=[float(z) for z in controls]
                    r['spatial_rivals']=int(np.count_nonzero(controls>=r['score']))
                    r['passed']=r['spatial_rivals']==0 and r['depth_rivals']<=1
                    return r
                for k in (['port_gate','no_ellipse_gate'] if test=='default' else ['port_gate']):
                    controls=np.array([a[k]['score'] for a in vals[1:]])
                    entry['cases'][test if k=='port_gate' else k]=compare(vals[0][k],controls)
                    if k=='port_gate' and test=='default':
                        add=response(measure[i],d['rate'][i],i,row,limit,height,W,injection=True)
                        entry['cases']['injection']=compare(add[k],controls)
            output.append(entry)
    return output

def verify(y,G,W):
    # Double-check prefix sums, ratio gate and quantized maxima by independent direct window fits.
    z=np.array([.1,2.1,2.6,10.6,125.1,314.1,648.1,1200.1])
    direct=np.full((2,len(y),len(z)),-np.inf)
    for j,r in enumerate(G):
        for k,a in enumerate(z):
            wave=geo.span(r,a)
            for i in range(len(r)-W+1):
                X=wave[i:i+W]
                Y=y[j,i:i+W]
                var=((Y-Y.mean(0))**2).sum()
                if var<=0.:continue
                B=np.linalg.lstsq(X,Y,rcond=None)[0]
                major,minor=np.linalg.svd(B,compute_uv=False)
                adj=1-float(np.sum((X@B-Y)**2))/var*(2*W-1)/(2*W-5)
                direct[1,j,k]=max(direct[1,j,k],adj)
                if minor>.1*major:direct[0,j,k]=max(direct[0,j,k],adj)
    alt=constrained_best(y,G,z,W)
    np.testing.assert_allclose(alt,direct,rtol=1.e-8,atol=1.e-8)
    ok=np.isfinite(direct)
    return dict(z=z.tolist(),tracks=len(y),windows=len(G[0])-W+1,
                max_abs=float(np.max(abs(direct[ok]-alt[ok]))),accepted=int(ok.sum()))


def summary(x):
    out={}
    for v in x:
        key=v['group'] if v['group']!='drawing' else 'drawing_'+str(int(-v['height']))
        a=out.setdefault(key,{})
        for case,values in v['cases'].items():
            b=a.setdefault(case,dict(count=0,passed=[],spatial=[],depth=[]))
            b['count']+=1
            if values['spatial_rivals']==0:b['spatial'].append(v['id'])
            if values['depth_rivals']<=1:b['depth'].append(v['id'])
            if values['passed']:b['passed'].append(v['id'])
    return out


def score(cache,work,day,start,label):
    stem=track.make_stem(day,start,label)
    g=geo.fields(cache,day,start)
    d=loc.positions(g,by_path=label=='path')
    report=json.loads((work/(stem+'_tracks.json')).read_bytes())
    path=work/(stem+'_tracks.npz')
    assert bp.signature(track.SOURCES)==report['code'] and bp.sha(path.read_bytes())==report['npz']
    key=bp.signature(track.SOURCES+('independent_score.py',))
    dest=work/(stem+'_score.json')
    if dest.is_file():
        old=json.loads(dest.read_bytes())
        if old['score_code']==key and old['data']==report['npz']:
            print(stem,'scores already computed')
            return
    with np.load(path,allow_pickle=False) as data:
        np.testing.assert_array_equal(d['index'],data['index'])
        np.testing.assert_array_equal(d['unique'],data['pixels'])
        values=data['values']
    limit=local_limit(g,d['s'],d['b'])
    print(stem,'angular limit',limit,flush=True)
    seed=bp.CFG['seed']+start+int(day)
    shuffle=np.random.default_rng(seed).permutation(d['b']['K'])
    y,med=unpack(d,values)
    sample=np.array([0,15,40,60])
    verify_result=verify(y[sample,TARGET],d['rate'][sample,TARGET],d['b']['W'])
    begin=time.time()
    records=evaluate_rows(d,y,limit,shuffle,loc.NAMES)
    sub=[]
    if label in ('image','path'):
        y0,alt=unpack(d,values,True)
        sub=evaluate_rows(d,y0,limit,shuffle,['survey'],'south9')
    hist=summary(records)
    obj=dict(track_code=report['code'],score_code=key,day=day,first=start,label=label,data=report['npz'],
             shift_pass=bool(report['control']['ok'] and report['first_measured_control']['ok']),
             checks=verify_result,angular_limit_m=limit,shuffle_seed=seed,location_info=loc.locations_json(d),
             block=stem,groups=hist,records=records,south9=summary(sub),south9_records=sub,
             offset_rms_px=np.sqrt((med*med).mean(axis=1)).tolist())
    bp.write(dest,obj)
    print(stem,'elapsed',round(time.time()-begin,3),{k:[len(a['passed']) for a in g.values()] for k,g in hist.items()},flush=True)


def merge(work,label='image'):
    assert label in ('image','path')
    rows=[]
    for first in bp.CFG['initial']:
        for day in geo.DAY:
            f=work/(track.make_stem(day,first,label)+'_score.json')
            rows.append(json.loads(f.read_bytes()))
    assert len(set(x['score_code'] for x in rows))==1
    out=dict(plan=bp.PIN,survey_plan=loc.ALT,blocks=[r['block'] for r in rows],
             valid_controls=[r['shift_pass'] for r in rows],results={})
    def table(group,slot):
        base=[v[slot][group] for v in rows]
        gate=3 if group in loc.NAMES else 5
        coll={}
        for case in base[0]:
            c=[q[case] for q in base]
            win=lambda eq,i,j:sorted(set.intersection(*(set(v[eq]) for v in c[i:j])))
            coll[case]=dict(sets=[v['passed'] for v in c],primary=win('passed',0,2),
                            repeat=win('passed',2,4),all=win('passed',0,4),
                            spatial_all=win('spatial',0,4),depth_all=win('depth',0,4))
        ready=[len(v['injection']['passed'])>=gate for v in base]
        return dict(required=gate,summary=coll,sensitive=ready,
                    passes=len(coll['default']['all'])>=gate and all(out['valid_controls']),
                    interpretable=all(ready) and all(out['valid_controls']))
    for group in rows[0]['groups']:out['results'][group]=table(group,'groups')
    out['south9']=table('survey','south9')
    if label=='path':
        # A second path cannot alter the survey inputs or scores.
        orig=json.loads((work/'independent_result.json').read_bytes())
        assert out['results']['survey']==orig['results']['survey'] and out['south9']==orig['south9']
        agreement=[]
        for a in rows:
            f=work/(track.make_stem(a['day'],a['first'],'image')+'_score.json')
            other=json.loads(f.read_bytes())
            assert other['score_code']==a['score_code']
            def vals(z):
                return [t['cases'] for t in z['records'] if t['group']=='survey']
            agreement.append(vals(a)==vals(other))
        out['secondary']='https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7681881313'
        out['survey_exact']=agreement
        bp.write(work/'independent_projection.json',out)
        return
    once=json.loads((work/(track.make_stem('20240916',100000,'once')+'_score.json')).read_bytes())
    assert once['score_code']==rows[0]['score_code']
    out['amplitude_repeat']=dict(block=once['block'],control=once['shift_pass'],groups=once['groups'])
    bp.write(work/'independent_result.json',out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--day',choices=list(geo.DAY))
    p.add_argument('--start',type=int,choices=bp.CFG['initial'])
    p.add_argument('--label',choices=['image','once','path'],default='image')
    p.add_argument('--merge',action='store_true')
    a=p.parse_args()
    if a.merge:merge(a.work,a.label)
    else:score(a.cache,a.work,a.day,a.start,a.label)
