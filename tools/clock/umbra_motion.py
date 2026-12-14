"""Khufu displacement check, independent implementation.
Recompute from three local Umbra SICD files, or report from a small table of measured shifts.
See https://github.com/kravtsovd/giza-radar-check/issues/34 for the scope.
Reference https://github.com/phantomsc2/sar-tomography-reproduction/tree/98973a7f85d3937656f3e1a2ea2f0e4a671e6307
"""
from pathlib import Path
import argparse, hashlib, json, time
import numpy as np
from scipy import fft
from scipy.signal.windows import tukey
from scipy.spatial.distance import pdist

DATA=('2023-03-08-07-57-53_UMBRA-04','2023-02-07-07-58-27_UMBRA-05','2023-02-08-07-54-55_UMBRA-04')
METRICS=('steps','detrended','span')
RUNS=('primary','rectangular','fifteen','pavement')
POS=np.array([0,-3,-2,-1,1,2,3])
HERE=Path(__file__).resolve().parent
SOURCE='https://github.com/kravtsovd/giza-radar-check/issues/34'
MARCH=np.array([.2314488856463521,.2092313096458752])
SCAN=[[.0801,.0994,.0776,.1437,-.78],[.1227,.3979,.1068,.4899,-2.57],[1.4106,1.3907,.8411,2.5043,.07]]


def scalar(a):
    if isinstance(a,np.ndarray):return a.tolist()
    if isinstance(a,np.generic):return a.item()
    raise TypeError(type(a))


def write(path,data):
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(data,default=scalar,allow_nan=False,indent=1)+'\n')
    temp.replace(path)


def metrics(track,centers):
    path=np.vstack([np.zeros(2),track[:,:2]]).cumsum(axis=0)
    x=centers-np.mean(centers)
    zero=path-path.mean(axis=0)
    residual=zero-x[:,None]*np.sum(x[:,None]*zero,axis=0)/np.sum(x*x)
    rms=lambda v:np.sqrt(np.mean(np.sum(v*v,axis=1)))
    return [rms(track[:,:2]),rms(residual),max(pdist(path))]


def compare(table,quality,i):
    controls=np.delete(table,i,axis=0)
    med=np.median(controls,axis=0)
    mad=1.4826*np.median(abs(controls-med),axis=0)
    mad=np.where(mad>np.finfo(float).eps,mad,np.std(controls,axis=0,ddof=1))
    low,high=controls.min(0),controls.max(0)
    x=table[i]
    z=np.divide(x-med,mad,out=np.zeros_like(x),where=mad>0)
    out=(abs(z)>=3)&((x<low)|(x>high))
    ok=quality[i]>=.75 and np.median(np.delete(quality,i))>=.75
    return dict(site=i,table=np.stack([x,med,low,high,z],axis=1),directions=np.where(out,np.sign(z),0).astype(int),
                rank_high=1+(controls>x).sum(0),quality=bool(ok),passed=bool(ok and out.sum()>=2))


def compare_series(tracks,centers):
    table=np.array([metrics(t,centers) for t in tracks])
    rev=np.array([metrics(-t[::-1],centers[::-1]) for t in tracks])
    error=abs(rev-table).max()
    assert error<1e-9
    q=(tracks[:,:,2]>=8).mean(1)
    scores=[compare(table,q,i) for i in range(7)]
    return dict(motion=table,min_psr=tracks[:,:,2].min(1),fraction_at_least_8=q,
                reassign=scores,reverse_error=error)


def layout(meta,run):
    step=np.array([meta.Grid.Row.SS,meta.Grid.Col.SS])
    dim=2*np.rint(600*MARCH/step).astype(int)
    space,pad=np.rint(np.array([2000,1024])*MARCH[1]/step[1]).astype(int)
    height=75.74 if run=='pavement' else float(meta.GeoData.SCP.LLH.HAE)
    pix,err,n=meta.project_ground_to_image_geo([29.9792,31.1342,height])
    r,c=np.rint(pix).astype(int)
    assert err<.01
    nr,nc=dim
    dy=nr//2
    dx=nc//2+3*space+pad
    rect=[r-dy,r+dy,c-dx,c+dx]
    assert rect[0]>=0 and rect[1]<=meta.ImageData.NumRows
    assert rect[2]>=0 and rect[3]<=meta.ImageData.NumCols
    assert space>=nc
    return dict(step=step,dimensions=dim,gap=space,guard=pad,hae=height,center=pix,
                rectangle=rect,residual_m=err,columns=c+space*POS,sites_offset=POS)


def windows(meta,n,run):
    f=fft.fftshift(fft.fftfreq(n,meta.Grid.Col.SS))
    active=np.where((f>=meta.Grid.Col.DeltaK1)&(f<=meta.Grid.Col.DeltaK2))[0]
    assert (np.diff(active)==1).all()
    count=len(active)
    width=round(count/2)
    looks=15 if run=='fifteen' else 30
    begins=active[0]+np.rint(np.linspace(0.,count-width,looks)).astype(int)
    w=tukey(width,.25).astype('f') if run!='rectangular' else np.ones(width,'f')
    weights=np.zeros((looks,n),'f')
    for i,b in enumerate(begins):weights[i,b:b+width]=w
    common=((weights[1:]>0)&(weights[:-1]>0)).sum(1)/(w>0).sum()
    a=weights.astype(float)**2
    centers=np.sum(a*f,1)/a.sum(1)
    return fft.ifftshift(weights,axes=1),dict(supported=count,width=width,starts=begins,
                         adjacent_intersection=common,cycles_per_m=centers)


def prepare(magnitude):
    x,y=magnitude.shape
    pairs=magnitude.reshape(x//2,2,y//2,2).mean((1,3))
    t=np.log1p(pairs)
    t-=t.mean(dtype=float)
    t*=np.hanning(x//2).astype('f')[:,None]
    t*=np.hanning(y//2).astype('f')
    return fft.fft2(t,workers=1)


def align(left,right):
    spectrum=left*right.conj()
    spectrum/=np.maximum(abs(spectrum),np.finfo('f').eps)
    s=abs(fft.ifft2(spectrum,workers=1))
    pos=np.unravel_index(np.argmax(s),s.shape)
    u,v=pos
    def peak(y,k):
        m=len(y)
        a,b,c=np.log(np.maximum(y[[(k-1)%m,k,(k+1)%m]],np.finfo('f').tiny)).astype(float)
        d=(a-b)+(c-b)
        step=0. if abs(d)<1e-30 else np.clip((a-c)*.5/d,-1,1)
        z=k+step
        return 2*(z-m if z>m/2 else z)
    def clear(n,a):
        offset=(np.arange(n)-a)%n
        return (offset>5)&(offset<n-5)
    sidelobe=s[clear(s.shape[0],u)[:,None]|clear(s.shape[1],v)]
    psr=(float(s[pos])-float(sidelobe.mean()))/float(sidelobe.std())
    return [peak(s[:,v],u),peak(s[u,:],v),psr]


def plant(chip,i,amp):
    # signed displacement is applied to the complex chip before measuring amplitude.
    if amp==0:return chip
    offset=amp*(1 if i%2==0 else -1)
    if float(offset).is_integer():return np.roll(chip,int(offset),axis=1)
    frequencies=fft.fftfreq(chip.shape[1])
    phase=np.exp(-2j*np.pi*offset*frequencies).astype('complex64')
    return fft.ifft(fft.fft(chip,axis=1,workers=1)*phase,axis=1,workers=1)


def validate(chip):
    # Same first look twice, then translations with known sign and size.
    ref=prepare(abs(chip))
    rows=[]
    for size in (0,.125,.25,.5,1,2,4):
        for sign in (1,-1) if size else (1,):
            target=size*sign
            dx=plant(chip,0,target)
            r,c,q=align(ref,prepare(abs(dx)))
            rows.append(dict(applied=target,corrective_rc=[r,c],error=c+target,psr=q))
    return rows

def measure(reader,meta,run):
    L=layout(meta,run)
    a,b,c,d=L['rectangle']
    strip=np.asarray(reader[a:b,c:d],dtype='complex64')
    assert strip.shape==(b-a,d-c)
    transform=fft.fft(strip,axis=1,workers=1)
    del strip
    weights,info=windows(meta,d-c,run)
    half=L['dimensions'][1]//2
    segments=[slice(int(col-c-half),int(col-c+half)) for col in L['columns']]
    hold={}
    paths={}
    extra={}
    for j,w in enumerate(weights):
        look=fft.ifft(transform*w,axis=1,workers=1,overwrite_x=True)
        for ix,sl in enumerate(segments):
            sample=look[:,sl]
            if not ix and j==0 and run=='primary':extra['controlled_pairs']=validate(sample)
            candidates={str(ix):sample}
            if not ix and run=='primary':
                candidates.update(shared=np.roll(sample,2,axis=1),odd=plant(sample,j,1),
                                  even=plant(sample,j,2),quarter=plant(sample,j,.25))
            for key,im in candidates.items():
                current=prepare(abs(im))
                if j:paths[key].append(align(hold[key],current))
                else:paths[key]=[]
                hold[key]=current
        del look
    return dict(layout=L,spectrum=info,shifts=paths,diagnostics=extra)


def filehash(path):
    h=hashlib.sha256()
    with path.open('rb') as src:
        while block:=src.read(8388608):h.update(block)
    return h.hexdigest()


def build(directory,work):
    from sarpy.io.complex.converter import open_complex
    work.mkdir(exist_ok=True,parents=True)
    signature=filehash(Path(__file__))
    for scene in DATA:
        path=directory/(scene+'_SICD.nitf')
        checksum=filehash(path)
        with open_complex(str(path)) as reader:
            hdr=reader.get_sicds_as_tuple()[0]
            for run in RUNS:
                target=work/(scene+'_'+run+'.json')
                if target.exists():
                    q=json.loads(target.read_bytes())
                    if q['signature']==signature and q['sha256']==checksum:continue
                tick=time.monotonic()
                m=measure(reader,hdr,run)
                write(target,dict(source=SOURCE,scene=scene,sha256=checksum,signature=signature,run=run,**m))
                print(scene,run,round(time.monotonic()-tick,2),flush=True)


def assess(paths,centers):
    t=np.array([paths[str(i)] for i in range(7)])
    result=compare_series(t,centers)
    if 'shared' not in paths:return result
    test={}
    for key,size in [('shared',0),('quarter',.25),('odd',1),('even',2)]:
        tr=t.copy()
        tr[0]=paths[key]
        expected=2*size*(-1.)**np.arange(tr.shape[1])
        change=tr[0,:,:2]-t[0,:,:2]
        observed=change[:,1]
        test[key]=dict(applied_amplitude=size,expected_step=2*size,median_recovered=np.median(observed*(-1.)**np.arange(tr.shape[1])),
                       rms_error=np.sqrt(np.mean((observed-expected)**2)),row_rms=np.sqrt(np.mean(change[:,0]**2)),
                       score=compare_series(tr,centers)['reassign'][0])
    result['injection']=test
    return result


def analyze(work):
    runs={}
    for run in RUNS:
        blocks=[]
        for scene in DATA:
            q=json.loads((work/(scene+'_'+run+'.json')).read_bytes())
            assert q['scene']==scene and q['run']==run and q['source']==SOURCE
            z=assess(q['shifts'],np.array(q['spectrum']['cycles_per_m']))
            print(scene,run,z['reassign'][0]['table'][:,0].round(5),z['reassign'][0]['table'][:,4].round(3),z['reassign'][0]['passed'])
            blocks.append(dict(scene=scene,**z))
        common=[]
        for i in range(7):
            scores=[b['reassign'][i] for b in blocks]
            sig=np.array([a['directions'] for a in scores])
            same=(sig[0]!=0)&(sig==sig[0]).all(0)
            common.append(dict(site=i,consistent=same,flags=sig,
                passed=bool(all(a['passed'] for a in scores) and same.sum()>=2)))
        runs[run]=dict(blocks=blocks,cross=common)
    delta=abs(runs['primary']['blocks'][0]['reassign'][0]['table']-SCAN)
    match=bool(np.all(delta[:,:4]<=.001) and np.all(delta[:,4]<=.05))
    print('March agreement',match,delta.max(0),'transfer',runs['primary']['cross'][0]['passed'])
    return dict(plan=SOURCE,reference='https://github.com/phantomsc2/sar-tomography-reproduction/tree/98973a7f85d3937656f3e1a2ea2f0e4a671e6307',
              sites=POS,metrics=METRICS,table_columns=['target','median','min','max','robust_z'],
              motion_units='image samples',order=DATA,runs=runs,reference_values=SCAN,
              replicated=match,difference=delta)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--sicd',type=Path)
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    if args.sicd:build(args.sicd,args.work)
    write(args.out,analyze(args.work))

