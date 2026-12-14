"""One phase history per added point, before aperture filtering.
The full first read and code hashes are verified by independent_image and independent_track.
Plan https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7683719602
"""
from pathlib import Path
import numpy as np
from scipy import fft
import tempfile
import argparse
import json
import time
import hashlib
from independent_score import bp,track,geo,loc,unpack,response,SITE_COUNT,TARGET

SOURCE='https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7683719602'
FILES=track.SOURCES+('independent_score.py','independent_point.py')
MM=(0,1,10)
POWER=(1,100)
NSTEP=32


def trial(g,d,gr,i):
    row=d['rows'][i]
    assert row['group']=='port' and row['shift']==0
    t=g['t']
    K=d['b']['K']
    z=row['height']-row['target_m']
    values=geo.geometry(g,d['position'][i,TARGET],d['b'])
    angle=d['rate'][i,TARGET]*geo.path_index(z)
    order=np.argsort(values['time'])
    tt=values['time'][order]
    x=angle[order]
    def phase(u):
        k=np.clip(np.searchsorted(tt,u)-1,0,K-2)
        return x[k]+(u-tt[k])/(tt[k+1]-tt[k])*(x[k+1]-x[k])
    np.testing.assert_allclose(phase(values['time']),angle,atol=1e-10,rtol=1e-14)
    j,k=d['pixels'][i,TARGET]
    spot=gr['x'][k]*gr['u']+gr['y'][j]*g['az']
    shift=np.cos(phase(t))[:,None]*gr['u']+np.sin(phase(t))[:,None]*g['az']
    np.testing.assert_allclose(np.linalg.norm(shift,axis=1),1,atol=1e-12)
    def length(p):
        return sum(np.linalg.norm(src-p,axis=1)-np.linalg.norm(src,axis=1) for src in (g['p'],g['q']))
    delay=np.stack([length(spot+u*1.e-3*shift) for u in MM])
    assert delay.shape==(len(MM),len(t)) and np.max(abs(delay[-1]-delay[0]))<=.02000001
    meta=dict(id=row['id'],site=i,rc=[int(j),int(k)],height_m=row['target_m'],depth_m=z,
              trigger_time_s=[float(tt[0]),float(tt[-1])],full_time_s=[float(t[0]),float(t[-1])],
              phase_cycles=float((angle[order[-1]]-angle[order[0]])/(2*np.pi)),
              mean_Hz=float((x[-1]-x[0])/(2*np.pi*np.ptp(tt))),
              ten_mm_path_change_mm=[float(f(delay[-1]-delay[0])*1000) for f in (min,max)])
    return delay,meta


def selection(d,i):
    # the aperture transform acts on full columns. Outside these columns no pixel reaches any of the 95 patches.
    group=d['index'][i*SITE_COUNT:(i+5)*SITE_COUNT]
    ref=d['index'][-40:-20]
    ids=np.unique(np.r_[group,ref])
    cols=np.unique(d['unique'][ids,1,None]+np.arange(-64,64))
    assert len(group)==5*SITE_COUNT and len(ref)==20 and min(cols)>=0 and max(cols)<d['meta']['cols']
    return ids,cols


def echo(delta,F,weight,hamming):
    t=np.exp((-2j*np.pi/geo.C)*delta[:,None]*F)
    z=np.asarray(t*hamming*weight[:,None],np.complex64)
    n,N=z.shape
    M=8*N
    pad=np.zeros((n,M),np.complex64)
    pad[:,:N//2]=z[:,N//2:]
    pad[:,-(N//2):]=z[:,:N//2]
    return fft.ifft(pad,axis=1,norm='forward',overwrite_x=True,workers=1)


def direct(q,delay,F,weight,taper,step):
    M=q.shape[-1]
    k=np.floor(delay[:,None]*(M*step/geo.C)+np.arange(-2,3)).astype(int)
    total=0.
    l=np.arange(len(F))-len(F)//2
    for j in [0,len(q)//2,len(q)-1]:
        a=np.exp(2j*np.pi*(k[j,:,None]/M*l-delay[j]*F/geo.C))
        truth=(a*taper).sum(axis=1)*weight[j]
        error=abs(truth-q[j,k[j]%M])/(weight[j]*taper.sum())
        total=max(total,float(error.max()))
    assert total<3.e-6,total
    return total


def source(g,d,work,cache,raw,day,stem):
    # a unit physical echo has inverse format weight on disk and one remaining AmpSF in this port.
    info=json.loads((work/(stem+'.json')).read_bytes())
    check=work/(stem+'.npz')
    assert info['code']==bp.signature() and info['npz']==bp.sha(check.read_bytes())
    with np.load(check,allow_pickle=False) as f:recorded=f['image']
    prev=json.loads((work/(stem+'_score.json')).read_bytes())
    path=work/(stem+'_tracks.npz')
    assert bp.sha(path.read_bytes())==prev['data'] and prev['score_code']==bp.signature(FILES[:-1])
    with np.load(path,allow_pickle=False) as f:
        np.testing.assert_array_equal(f['index'],d['index'])
        np.testing.assert_array_equal(f['pixels'],d['unique'])
        baseline=f['values']
    if raw is None:return recorded,baseline,info,prev,None
    buf,amp,step,off=bp.inputs(cache,day,raw,g)
    n,N,_=buf.shape
    h=hashlib.sha256()
    for u in range(0,n,128):h.update(buf[u:u+128].tobytes())
    assert info['signal_offset']==off and h.hexdigest()==info['signal_sha256']
    return recorded,baseline,info,prev,(amp,step,N)


def focus(g,d,gr,cols,delay,work,stem,scene,label,add,info,mini):
    name=work/(stem+'_point_'+label+'.npz')
    stats=name.with_suffix('.json')
    code=bp.signature(FILES)
    if not mini and name.exists() and stats.exists():
        meta=json.loads(stats.read_bytes())
        if meta['code']==code and meta['sha256']==bp.sha(name.read_bytes()) and meta['image']==info['npz']:
            with np.load(name,allow_pickle=False) as f:
                np.testing.assert_array_equal(f['cols'],cols)
                np.testing.assert_array_equal(f['delay'],delay)
                return f['images'],meta
    amp,step,N=scene
    coeff=bp.paths(g,gr)
    F=g['fc']+step*(np.arange(N)-N//2)
    assert N%2==0 and len(F)==N
    hamming=np.hamming(N).astype(np.float32)
    M=8*N
    n=len(amp) if not mini else NSTEP
    rows=gr['y']
    x=gr['x'][cols]
    local={**gr,'x':x}
    images=np.zeros((len(MM),len(rows),len(x)),np.complex64)
    perf=[]
    per=step*M/geo.C
    turns=g['fc']/geo.C
    started=time.monotonic()
    dummy=np.zeros(1,np.complex64)
    for a in range(0,n,NSTEP):
        b=min(n,a+NSTEP)
        for r,image in enumerate(images):
            q=echo(delay[r,a:b],F,amp[a:b],hamming)
            if a==0:freq_test=direct(q,delay[r,a:b],F,amp[a:b],hamming.astype(float),step)
            error=add(b-a,len(rows),len(x),M,x,rows,coeff[a:b],q,amp[a:b],per,turns,image,dummy,0)
            if error:raise ArithmeticError(error)
            if a==0:
                check=bp.direct_check(local,q,coeff[a:b],amp[a:b],per,turns,image,dummy,False)
                perf.append(dict(reference=check,local_frequency_error=freq_test))
        if a==0 or b%2048==0 or b==n:
            print(stem,label,'focused',b,n,len(x),round(time.monotonic()-started,2),flush=True)
    meta=dict(code=code,image=info['npz'],checks=perf,columns=len(cols),rows=len(rows),n=n)
    if not mini:
        bp.save(name,images=images,delay=delay,cols=cols)
        meta['sha256']=bp.sha(name.read_bytes())
        bp.write(stats,meta)
    return images,meta

def collect(img,d,ids,baseline):
    view=track.Views(img,d)
    b=d['b']
    c=b['first_center']+b['step']*np.arange(b['K'])
    h=b['sep']//2
    val=baseline.copy()
    for k,mid in enumerate(c):
        for j in range(0,len(ids),track.BATCH):
            idx=ids[j:j+track.BATCH]
            val[k,idx]=track.register(view.patch(mid-h,idx),view.patch(mid+h,idx))
    view.get.cache_clear()
    return val


def verify_block(recorded,d,baseline):
    ids=np.unique(np.concatenate([selection(d,i)[0] for i in range(0,20,5)]))
    test=collect(recorded,d,ids,baseline)
    np.testing.assert_array_equal(test[:,ids,:2],baseline[:,ids,:2])
    return int(len(ids)*len(test))


def score(d,i,matrix,limit,pre):
    y,offsets=unpack(d,matrix)
    levels=[]
    for j in range(i,i+5):
        row=d['rows'][j]
        assert row['id']==d['rows'][i]['id']
        levels.append(response(y[j],d['rate'][j],j,row,limit,row['target_m'],d['b']['W']))
    result={}
    for gate in ['port_gate','no_ellipse_gate']:
        center=levels[0][gate]
        spatial=[s[gate]['score'] for s in levels[1:]]
        n=sum(int(q>=center['score']) for q in spatial)
        peak=center['global_height_m']
        hit=bool(n==0 and center['depth_rivals']<=1)
        good=bool(peak is not None and abs(peak-d['rows'][i]['target_m'])<=2.)
        result[gate]=dict(value=center['score'],depth_rivals=center['depth_rivals'],location_rivals=n,
                          locations=spatial,global_height_m=peak,global_score=center['global_score'],
                          joint=hit,peak_hit=good,both=bool(hit and good))
    v=y[i,TARGET]
    delta=(v-pre[i,TARGET])
    def rms(v):return float(1.e3*np.sqrt(np.mean(np.sum(v*v,axis=-1))))
    result['change_RMS_mm']=rms(delta)
    result['center_RMS_mm']=rms(v)
    result['fraction_same']=float(np.mean((delta==0).all(axis=-1)))
    return result


def run_site(g,d,gr,site,work,stem,scene,recorded,baseline,info,prev,add,mini):
    delay,meta=trial(g,d,gr,site)
    name=meta['id']
    path=work/(stem+'_point_'+name+'_scores.json')
    if not mini and path.exists():
        read=json.loads(path.read_bytes())
        if read['signature']==bp.signature(FILES) and read['image']==info['npz']:
            return read
    ids,cols=selection(d,site)
    images,focus_meta=focus(g,d,gr,cols,delay,work,stem,scene,name,add,info,mini)
    if mini:
        print('checks',focus_meta['checks'])
        return {}
    i,j=meta['rc']
    core=np.s_[i-12:i+12,j-16:j+16]
    assert recorded[core].shape==(24,32)
    def energy(img):return float(np.sum(np.abs(img[core].astype(complex))**2))
    def expand(img):
        data=np.zeros_like(recorded)
        data[:,cols]=img
        return data
    e0=energy(expand(images[0]))
    patch=energy(recorded)
    assert e0>0 and patch>0
    gain=float(np.sqrt(patch/e0))
    pre=unpack(d,baseline)[0]
    limit=prev['angular_limit_m']
    base=score(d,site,baseline,limit,pre)
    check=prev['records'][site//5]['cases']['default']
    assert abs(base['port_gate']['value']-check['score'])<1e-10
    assert base['port_gate']['joint']==check['passed']
    item=dict(signature=bp.signature(FILES),image=info['npz'],protocol=SOURCE,block=stem,
              position=meta,baseline=base,frequency_and_path_checks=focus_meta['checks'],
              selected_patches=int(len(ids)),selected_columns=int(len(cols)),measured_core_energy=patch,
              unit_point_core_energy=e0,equal_power_scale=gain,results=[])
    partial=path.with_suffix('.partial.json')
    if partial.exists():
        snap=json.loads(partial.read_bytes())
        assert snap['signature']==item['signature'] and snap['image']==item['image']
        item['results']=snap['results']
    started=time.monotonic()
    for p in POWER:
        for r,mm in enumerate(MM):
            if any(x['power']==p and x['radius_mm']==mm for x in item['results']):continue
            point=expand(images[r])
            norm=energy(point)/e0
            data=recorded+np.float32(gain*np.sqrt(p))*point
            if not mm:assert abs(norm-1.)<1e-8
            m=collect(data,d,ids,baseline)
            res=score(d,site,m,limit,pre)
            item['results'].append(dict(power=p,radius_mm=mm,retained_ratio=norm,
                                        combined_vs_real=energy(data)/patch,**res))
            bp.write(partial,item)
            show=res['port_gate']
            print(stem,name,p,mm,'hit',show['joint'],show['global_height_m'],
                  'retained',round(norm,4),'elapsed',round(time.monotonic()-started,2),flush=True)
    bp.write(path,item)
    return item


def combine(blocks):
    assert len(blocks)==4 and len({q['name'] for q in blocks})==4
    reports=[]
    for gate in ['port_gate','no_ellipse_gate']:
        for p in POWER:
            def filtered(key,mm):
                return [[s['position']['id'] for s in b['sites'] if next(
                    r for r in s['results'] if r['power']==p and r['radius_mm']==mm)[gate][key]]
                    for b in blocks]
            static=filtered('joint',0)
            for mm in MM:
                joint=filtered('joint',mm)
                both=filtered('both',mm)
                peak=filtered('peak_hit',mm)
                ok=set.intersection(*map(set,both))-set.union(*map(set,static))
                same=set.intersection(*map(set,joint))
                power=[r['retained_ratio'] for b in blocks for s in b['sites']
                       for r in s['results'] if r['radius_mm']==mm and r['power']==p]
                stats=dict(gate=gate,power=p,mm=mm,joint_by_block=joint,peak_by_block=peak,both_by_block=both,
                     same_joint=sorted(same),passed_all_vs_static=sorted(ok),crossed=len(ok)>=3,
                     joint_total=sum(map(len,joint)),peak_total=sum(map(len,peak)),both_total=sum(map(len,both)),
                     core_retention=np.quantile(power,[0,.5,1]).tolist())
                reports.append(stats)
                print(gate,p,mm,stats['joint_total'],stats['peak_total'],stats['both_total'],sorted(ok))
    return dict(plan=SOURCE,signature=bp.signature(FILES),summary=reports,blocks=blocks)


def main(a):
    blocks=[]
    with tempfile.TemporaryDirectory() as td:
        add=bp.load_cpp(td)
        for start in bp.CFG['initial']:
            for day in geo.DAY:
                stem=track.make_stem(day,start,'image')
                tag=a.work/(stem+'_point.json')
                if not a.cache:
                    r=json.loads(tag.read_bytes())
                    assert r['signature']==bp.signature(FILES)
                    blocks.append(r)
                    continue
                g=geo.fields(a.cache,day,start)
                d=loc.positions(g)
                gr=bp.grid(g,d['s'])
                v,m,info,prev,scene=source(g,d,a.work,a.cache,a.raw,day,stem)
                assert scene
                recorded=0 if a.mini else verify_block(v,d,m)
                print(stem,'zero',recorded,flush=True)
                result=[]
                for i in range(0,20,5):
                    result.append(run_site(g,d,gr,i,a.work,stem,scene,v,m,info,prev,add,a.mini))
                    if a.mini:return
                block=dict(name=stem,verified=recorded,signature=bp.signature(FILES),
                           source=info['source'],signal_sha256=info['signal_sha256'],sites=result)
                bp.write(tag,block)
                blocks.append(block)
    bp.write(a.out,combine(blocks))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--raw',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--mini',action='store_true')
    main(parser.parse_args())

