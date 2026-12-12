"""Focused point contrast on the actual eight sparse and dense pulse groups.

The reference is the pre-injection image in each block. See contrast-plan.json
and sections 10 and 21 of PASSO2_CATENA linked there.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from argparse import ArgumentParser
import os,ctypes as ct,subprocess,time
from scipy.fft import fft,next_fast_len
from apex_data import HERE,PLAN,ROWS,build,project,load,taper,read,finger,range_match,C,np,json,ecef,D,I,Z
from apex import wave,transfer,assess,FREQ,LEV,PHASE,save
PATH=HERE/'contrast-plan.json'
EXP=read(PATH)
if finger(PATH)!='3a966028a69dc097f29d557852c999465d45166546b9b8217a6116059fbcd3c1' or finger(HERE/'apex-response.json')!=EXP['old']:
    raise ValueError('Contrast protocol or original result changed')
NX,NY=1200,128
CENTER=NX//2*NY+NY//2
PROBES=np.array([0,NY-1,NY*(NX-1),NX*NY-1,CENTER,CENTER+NY+1,CENTER-11*NY+4,CENTER+137*NY-27,CENTER-580*NY-36],np.int32)
db=lambda ratio:10.*np.log10(ratio)
def compile_kernel(d):
    dest=Path(d)/'focus.so'
    subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-O3','-fPIC','-shared',str(HERE/'focus.cpp'),'-o',str(dest)],check=True)
    fun=ct.CDLL(str(dest)).line
    fun.argtypes=[D,ct.c_int,D,D,D,Z,ct.c_int,ct.c_double,ct.c_double,ct.c_double,ct.c_double,Z,Z,ct.c_int,Z,ct.c_int,I]
    fun.restype=ct.c_int
    return fun

def plane(folder,row):
    # the SLC col direction points down matrix rows. Project offsets along the slant-plane normal.
    file=folder/row['product'].replace('_CPHD_','_SLC_').replace('.cphd','_extended.json')
    day=file.name.split('_')[-3][:8]
    assert finger(file)==EXP['metadata'][day]
    g=read(file)['collect']['image']['image_geometry']
    origin=ecef([row['target']],PLAN['origin'])[0]
    axes=np.array([g['col_direction'],g['row_direction']])
    spacing=np.array([g['col_sample_spacing'],g['row_sample_spacing']])
    up,norm=[np.array(g[k]) for k in ['ground_plane_normal','slant_plane_normal']]
    axis=axes*spacing[:,None]
    assert abs(np.dot(up,norm))>.5
    step=axis-np.outer(axis.dot(up)/np.dot(up,norm),norm)
    nos=np.arange(NX*NY)
    ref=np.c_[nos//NY-NX//2,nos%NY-NY//2]
    field=np.ascontiguousarray(origin+ref.dot(step))
    assert np.array_equal(field[CENTER],origin)
    assert np.max(abs((field-origin).dot(up)))<1e-6
    assert np.max(abs((field-origin).dot(axes.T)/spacing-ref))<.01
    return field,dict(product=file.name,day=day,slant_spacing=spacing,steps_ecef=step,
        ground_pixel=np.linalg.norm(step,axis=1),ground_extent_m=np.linalg.norm(step,axis=1)*[NX,NY])

def image(data,meta,row,s,engine,store=None):
    pos,ledger=plane(meta,row)
    shape,raw,fields,digest=load(data,row)
    assert s['identity']==digest and shape==s['time'].shape
    t0=time.monotonic()
    n=raw.shape[1];nfft=next_fast_len(4*n)
    uniform=np.zeros(NX*NY,complex)
    coherent=uniform.copy();look=uniform.copy();looks_power=np.zeros(len(look))
    w=np.hamming(shape[1]);w/=w.sum()
    zero=np.zeros(nfft,complex)
    peakerr=offerr=0.; checks=0
    prev=None
    receipt=np.zeros(len(PROBES)+1,complex)
    for j,u in enumerate(raw):
        d={k:a[j] for k,a in fields.items()}
        packed=u[:,0].astype(float)+1j*u[:,1].astype(float)
        a,b=s['lo'][j],s['hi'][j]
        if prev!=(a,b):
            ids=(np.arange(a,b)-(a+b)//2)%nfft
            val=taper(int(b-a))
            zero.fill(0)
            prev=a,b
        zero[ids]=packed[a:b]*d['AmpSF']*val
        # One transform per pulse. Every pixel uses its own exact two-way delay.
        spectrum=fft(zero,workers=1)
        verify=j in (0,len(raw)//2,len(raw)-1)
        rc=engine(pos,len(pos),d['TxPos'],d['RcvPos'],d['SRPPos'],spectrum,nfft,d['SCSS'],s['carrier'].ravel()[j],
                  1./len(raw),w[j%shape[1]],uniform,look,CENTER,receipt,len(PROBES) if verify else 0,PROBES)
        assert rc==0
        peakerr=max(peakerr,abs(receipt[0]-s['real'][j])/s['reference'])
        if verify:
            expected=range_match(packed,d,pos[PROBES],1)[0]
            offerr=max(offerr,np.max(abs(expected-receipt[1:]))/s['reference'])
            checks+=len(expected)
        if (j+1)%shape[1]==0:
            coherent+=look/shape[0];looks_power+=abs(look)**2/shape[0];look.fill(0)
    if peakerr>=2e-7 or offerr>=2e-7:raise ArithmeticError((peakerr,offerr))
    images={'uniform':abs(uniform)**2,'hamming':abs(coherent)**2,'individual_power':looks_power}
    if store:
        store.mkdir(exist_ok=True,parents=True)
        np.savez(store/(row['id']+'.npz'),uniform=uniform,hamming=coherent,individual_power=looks_power)
    ledger.update(central_rows=len(raw),center_max_err=peakerr,probe_count=checks,probe_max_err=offerr)
    print('focus',row['id'],round(time.monotonic()-t0,2),peakerr,offerr,flush=True)
    return images,ledger

def powers(s,z):
    q=z.reshape(*s['shape'],-1)
    w=np.hamming(q.shape[1]);w/=w.sum()
    looks=np.einsum('ijk,j->ik',q,w)
    return dict(uniform=abs(q.mean(axis=(0,1)))**2,hamming=abs(looks.mean(0))**2,
                individual_power=(abs(looks)**2).mean(0))

def describe(S,y):
    x=S.reshape(NX,NY)
    assert np.max(abs(S[CENTER]-y[0]))/y[1]<1e-6
    local=x[NX//2-50:NX//2+51,NY//2-4:NY//2+5]
    mask=np.ones((101,9),bool);mask[38:63,3:6]=False
    bg=dict(whole=S.mean(),half=x[300:900,32:96].mean(),quarter=x[450:750,48:80].mean(),
            local_median=np.median(local[mask]),local_mean=local[mask].mean(),core5_mean=x[598:603,62:67].mean())
    def compare(p):
        return dict(isolated_dB=db(y[1]/p),real_dB=db(y[0]/p),mixed_dB=db(y[2]/p),
              moving_half_mm_dB=db(y[3]/p),moving_tenth_mm_dB=db(y[4]/p))
    return dict(window_means=bg,**{k:compare(p) for k,p in bg.items()},excess_over_real_dB=db(y[1]/y[0]),
              peak_of_real_image_dB=db(S.max()/bg['whole']),rank_real=int((S>=S[CENTER]).sum()),cells=len(S),
              real_power=y[0],added_power=y[1],mixed_power=y[2],mean_look_normalization='Each complex sum divided by total weights before taking squared modulus')

def run_one(folder,meta,row,base,engine,store):
    s=project(folder,row,base)
    fields,ledger=image(folder,meta,row,s,engine,store)
    added=s['mixed']-s['real'][:,None]
    q=powers(s,np.column_stack([s['real'],added[:,0],s['mixed'][:,0],added[:,3],added[:,5]]))
    obs={k:describe(im,q[k]) for k,im in fields.items()}
    r=obs['uniform']['whole']
    print(row['id'],*[round(float(r[key]),4) for key in ('isolated_dB','real_dB','mixed_dB')],flush=True)
    return dict(id=row['id'],identity=s['identity'],target=row['target'],shape=s['shape'],aperture_s=np.ptp(s['time']),
                plane=ledger,measures=obs)

def main():
    cli=ArgumentParser()
    cli.add_argument('--capella-dir',type=Path,required=True);cli.add_argument('--metadata',type=Path,required=True)
    cli.add_argument('--save-grids',type=Path);cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    if not __debug__:raise RuntimeError('Use standard checking mode')
    proof=read(HERE/'apex-response.json')
    assert all(finger(HERE/k)==h for k,h in proof['code'].items())
    with TemporaryDirectory() as d:
        base=build(d);engine=compile_kernel(d)
        rows=[run_one(args.capella_dir,args.metadata,row,base,engine,args.save_grids) for row in ROWS]
    report=dict(plan=finger(PATH),code={k:finger(HERE/k) for k in ('contrast.py','focus.cpp')},
        source=EXP['sources'],old=EXP['old'],rows=rows,grid=[NX,NY],center=[600,64],
        note='Stationary isolated point over the focused power of the unmodified scene. A filled grid on one local plane through a historical pick. Nominal apex only. The maximum over the scene is an additional diagnostic, not the center value.')
    args.out.write_text(json.dumps(report,default=save,allow_nan=False,indent=1)+'\n')
    print(finger(args.out))
if __name__=='__main__':main()

