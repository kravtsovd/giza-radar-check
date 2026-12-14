"""Taper perturbations on original slabs. Protocol https://github.com/kravtsovd/giza-radar-check/issues/3#issuecomment-7690223513
Replay directory from https://github.com/kravtsovd/giza-radar-check/tree/main/tools/replay
"""
import argparse,os,sys,hashlib,json,inspect,time
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from scipy import fft
from scipy.linalg import cholesky
HERE=Path(__file__).resolve().parent
REPLAY=Path(os.environ.get('REPLAY_PATH',HERE.parent/'replay')).resolve()
sys.path.insert(0,str(REPLAY))
import measure as m
import score as s
assert Path(m.__file__).resolve().parent==Path(s.__file__).resolve().parent==REPLAY
SEL=np.r_[0:33,99:131]
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/3#issuecomment-7690223513'
WINDOWS=['original',4,1,16,'hann']

def open_inputs(root,day,check=True):
    ice=day=='20250602'
    p=REPLAY/(day+'.npz')
    src=json.loads(p.with_name(day+'-source.json').read_bytes())
    assert s.sha(p)==src['output_sha256']
    with np.load(p,allow_pickle=False)as d:
        data={k:d[k]for k in d.files if k.startswith('adjacent_')or k in ['lat_lon_hae','spacing','look_times','power','native_row_col','east_north']}
    folder=root/'ICEYE'if ice else root
    if check:
        assert m.sha(folder/src['product'])==m.HASHES[day]==src['input_sha256']
        assert m.sha(folder/src['metadata'])==src['metadata_sha256']
    sc=m.ice.Iceye(folder)if ice else m.core.Scene(folder/src['product'])
    rc,sp,cr,fi,func,power=m.model_inputs(sc,ice,data['lat_lon_hae'])
    np.testing.assert_allclose(rc,data['native_row_col'],atol=2e-7,rtol=0)
    np.testing.assert_array_equal(sp,data['spacing'])
    np.testing.assert_allclose(power,data['power'],rtol=1e-5)
    op=inspect.getclosurevars(func).nonlocals
    op.update(coarse=tuple(x[SEL] for x in cr),fine=tuple(x[SEL]for x in fi),scene=sc,spacing=sp,
          data=data,source=src,power=power[SEL],native_look=func,day=day)
    return op

def taper(d,t,width):
    # use exact replay types so that the zero change is a numerical control.
    rel=(d['times']-t)/(d['scene'].T/4)
    keep=abs(rel)<=1.
    raw=np.where(keep,.54+.46*np.cos(np.pi*rel),0.).astype('f')
    if width=='original':return raw,raw
    if width=='hann':
        return raw,np.where(keep,.5+.5*np.cos(np.pi*rel),0.).astype('f')
    ratio=np.clip((1-abs(rel))*(96/width),0.,1.)
    mod=raw*(.5-.5*np.cos(np.pi*ratio)).astype('f')
    return raw,mod

def energy(a):
    return float(np.sum(a.real*a.real+a.imag*a.imag,dtype='d'))
def phase(x):
    return dict(magnitude=float(abs(x)),real=float(x.real),imag=float(x.imag),degrees=float(np.degrees(np.angle(x))))

def register(d,width,save=None):
    cr,fi=d['coarse'],d['fine']
    prev=None
    history=[]
    patches=[]
    weights=np.zeros(2)
    for i,t in enumerate(d['data']['look_times']):
        ref,w=taper(d,t,width)
        weights+=energy(w-ref),energy(ref)
        img=d['inverse'](d['spectrum']*w)
        if width=='original'and i in(0,96,192):np.testing.assert_array_equal(img,d['native_look'](t))
        state=(fft.fft2(img[cr],axes=(1,2),workers=2),img[fi])
        if prev is not None:
            history.append(m.pair(prev,img,state[0],fi))
        patches.append(state[1])
        prev=state
    shift,cc,coarse,phi=map(np.asarray,zip(*history))
    out=dict(shift=shift,coarse=coarse,quality=cc,patches=np.asarray(patches),
             aperture_change=float(weights[0]/weights[1]))
    if save is not None:
        np.savez_compressed(save,shift=shift,coarse=coarse,quality=cc,phase=phi)
    return out

def residual(raw,spacing):
    v=raw*spacing
    v-=np.median(v[:,-32:,:],axis=1)[:,None,:]
    return v[...,0]+1j*v[...,1]

def factors(y):
    r=s.center(y[:,-32:])
    C=np.einsum('tr,ur->tu',r,r.conj())/r.shape[1]
    return cholesky(.75*C+.25*C.trace().real/len(C)*np.eye(len(C)),lower=True)

def rankset(y,atoms,L,power):
    a=s.whiten(atoms,L)
    b=s.whiten(s.center(y[:,:33]),L)
    q=s.statistic(a,b)
    r=s.rank(q)['beaten']
    rms=s.rank(np.sqrt(np.mean(abs(y[:,:33])**2,axis=0)))['beaten']
    p=s.rank(power[:33])['beaten']
    projection=np.vdot(a[:,0],b[:,0])/np.linalg.norm(a[:,0])
    info=dict(center=float(q[0]),score_rank=r,rms_rank=rms,power_rank=p,passed=r>=31 and r>max(rms,p),scores=q.tolist(),
              center_projection=phase(projection),center_norm=float(np.linalg.norm(b[:,0])))
    return info,projection

def changes(original,new):
    p0=original['patches']
    q=new['patches']
    out={}
    for label,sl in [('center',slice(1)),('all65',slice(None)),('controls',slice(1,33)),('references',slice(33,None))]:
        a=p0[:,sl]
        b=q[:,sl]
        dc=energy(b-a)/energy(a)
        dinc=energy(np.diff(b-a,axis=0))/energy(np.diff(a,axis=0))
        y0,y=original['adjusted'][:,sl],new['adjusted'][:,sl]
        xy=np.vdot(y0,y)/np.sqrt(energy(y0)*energy(y))
        out[label]=dict(energy_change=dc,increment_change=dinc,shift_change=energy(y-y0)/energy(y0),corr=phase(xy),
              axis_correlation=[float(np.corrcoef(f(y0).ravel(),f(y).ravel())[0,1]) for f in (np.real,np.imag)],
              coarse_changes=int(np.sum(np.any(original['coarse'][:,sl]!=new['coarse'][:,sl],axis=-1))))
    return out

def flips(base,test):
    a=np.array(base['scores'])
    b=np.array(test['scores'])
    k,j=np.triu_indices(len(a),1)
    test['center_order_flips']=int(np.sum((a[1:]<a[0])!=(b[1:]<b[0])))
    test['pairwise_flips']=int(np.sum((a[k]<a[j])!=(b[k]<b[j])))

def measure_day(root,day,cache=None):
    d=open_inputs(root,day)
    inp=d['data']
    atoms=s.center(np.exp(1j*inp['adjacent_along'][:,:33]*43/.48))
    times=inp['look_times']
    np.testing.assert_allclose(times,np.linspace(.25,.75,193)*d['scene'].T)
    rows=[]
    for width in WINDOWS:
        start=time.monotonic()
        file=cache/(day+'-'+str(width)+'.npz') if cache else None
        new=register(d,width,file)
        y=new['adjusted']=residual(new['shift'],d['spacing'])
        weighted,proj=rankset(y,atoms,factors(y),d['power'])
        if width=='original':
            original=new
            L=factors(y)
            first=weighted
            p0=proj
            dif=float(abs(new['shift']-inp['adjacent_shift'][:,SEL]).max())
            assert dif<1e-4,dif
            a=s.Acquisition(day,REPLAY).positions(('adjacent','along',.48,'whitened'),'King')[0]
            np.testing.assert_allclose(first['scores'],a,atol=5.e-7,rtol=1.e-4)
        fixed,p=rankset(y,atoms,L,d['power'])
        flips(first,weighted)
        flips(first,fixed)
        ratio=p/p0
        split=dict(retained=phase(ratio),difference=phase(1-ratio),retained_sq=float(abs(ratio)**2),
                  difference_sq=float(abs(1-ratio)**2),cross=float(2*np.real(ratio*np.conj(1-ratio))))
        assert abs(split['retained_sq']+split['difference_sq']+split['cross']-1)<1e-10
        delta=changes(original,new)
        rows.append(dict(setting=width,weight_change=new['aperture_change'],change=delta,weighted=weighted,
                          original_factor=fixed,original_projection_fractions=split))
        print(day,width,weighted['score_rank'],fixed['score_rank'],delta['center']['energy_change'],
              delta['center']['shift_change'],round(time.monotonic()-start,2),flush=True)
        del new
    d['scene'].f.close()
    return dict(day=day,raw_sha256=d['source']['input_sha256'],raw_shift_max_difference=dif,
         metadata_sha256=d['source']['metadata_sha256'],track_sha256=d['source']['output_sha256'],windows=rows)

def summarize(rows):
    primary=[x['windows'][1] for x in rows[1:]]
    fine=all(x['change']['center']['energy_change']<.01 for x in primary)
    count=sum(not x['weighted']['passed']for x in primary)
    return dict(phase='Applies only to this implementation. Window changes can also affect real signals.',
            both_below_one_percent=fine,failed_transfers=count,edge_sensitive=fine and count>0)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--cache',type=Path)
    args=p.parse_args()
    if args.cache:args.cache.mkdir(exist_ok=True)
    data=dict(plan=PLAN,dependencies={k:s.sha(REPLAY/k)for k in ['measure.py','slc_core.py','geography.py','score.py','iceye.py']},
         training=s.DATES[0],rows=[])
    for day in s.DATES:
        data['rows'].append(measure_day(args.root,day,args.cache))
        if len(data['rows'])==3:data['decision']=summarize(data['rows'])
        args.out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(data['decision'],s.sha(args.out))

