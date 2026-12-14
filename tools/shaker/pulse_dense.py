"""Complete and split Umbra experiments for the two public single tones.
https://github.com/kravtsovd/giza-radar-check/issues/4#issuecomment-7691317447
The complete array is streamed in short verified byte intervals. Only projections and their receipts are retained.
Use the same --folder, --index and --sicd as pulse_sample.py.
"""
from pulse_fit import *
from pulse_sample import get,os,time
from tempfile import NamedTemporaryFile
import fcntl,json
PROTOCOL='https://github.com/kravtsovd/giza-radar-check/issues/4#issuecomment-7691317447'
def write_npz(path,**items):
    assert not path.exists()
    with NamedTemporaryFile(dir=path.parent) as f:
        np.savez(f,**items)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name,path)

def chunks(folder,images,index,rc,fractions,i,limit):
    out=folder/(f'full{i}')
    out.mkdir(exist_ok=True)
    src=read(folder/f'fetch{i}_130147_512.json')
    checked=0
    with requests.Session()as client:
        h,p,t,ok,base,m,z=identity(folder,images,index,i,client)
        assert src['etag']==h['etag'] and src['url']==h['url']
        assert len(ok)==src['allowed'] and np.array_equal(ok,np.sort(np.unique(ok)))
        grid=np.vstack((rc,rc+fractions,rc))
        ticks=t[ok]
        path,carrier,r,a,err=projection((images/f't{i}.xml').read_bytes(),ticks,p[ok],grid)
        assert err<1.e-7
        path[:,66:]*=-1;carrier[66:]*=-1
        dynamic=sha(path.astype('<f8').tobytes()+carrier.astype('<f8').tobytes()+(Path(__file__).with_name('pulse_fit.py')).read_bytes())
        results=np.empty((len(ok),3,len(grid)),dtype=complex)
        count=np.zeros(len(ok),dtype=int)
        spans=[];errors=[];total=0
        start=time.monotonic()
        verified=0
        for j in range(0,len(ok),56):
            part=ok[j:j+56]
            lo=int(part[0]);hi=int(part[-1])+1
            Q=base+lo*8*m
            n=(hi-lo)*8*m
            check=out/f'{lo}.npz'
            if not check.exists():
                stamp=time.monotonic()
                data=get(client,h,Q,n)
                total+=n
                record=dict(first_byte=Q,length=n,sha256=sha(data),first=lo,stop=hi,pulses=len(part))
                block=[];errs=[];counts=[];repeats=0
                for it,k in enumerate(part):
                    off=(k-lo)*8*m
                    if str(k) in src['records']:
                        assert src['records'][str(k)]==[base+k*8*m,8*m,sha(data[off:off+8*m])]
                        repeats+=1
                    v=np.frombuffer(data,dtype='>c8',count=m,offset=off)
                    assert np.isfinite(v).all()
                    q=j+it
                    l,u=band(z,p[k],r[q],a[q])
                    mid=(l+u)//2
                    counts.append(u-l)
                    # identical interpolation grid on both halves gives full-band response by linearity.
                    def focused(bands,verify):
                        y,e=screen(v,bands,path[q],carrier,p[k,43],p[k,44],verify)
                        errs.extend(e)
                        return y
                    probe=(q%1024==0 or q==len(ok)-1)
                    L=focused((l,mid),probe)
                    H=focused((mid,u),probe)
                    if probe:
                        direct=focused((l,u),True)
                        assert np.max(abs(direct-(L+H)))<1.e-7*max(1.,abs(direct).max())
                    block.append([L+H,L,H])
                record['sparse_matches']=repeats
                assert np.isfinite(block).all() and max(errs or [0])<1.e-6
                write_npz(check,X=np.asarray(block),rows=part,identity=dynamic,record=json.dumps(record),
                    counts=counts,checks=errs)
                del data
                if limit>0:
                    rest=n/(1.e6*limit)-(time.monotonic()-stamp)
                    if rest>0:time.sleep(rest)
            with np.load(check,allow_pickle=False) as f:
                assert dynamic==str(f['identity']) and np.array_equal(f['rows'],part)
                row=json.loads(str(f['record']))
                assert row['first_byte']==Q and row['length']==n
                spans.append(row)
                errors.extend(f['checks'])
                results[j:j+len(part)]=f['X']
                count[j:j+len(part)]=f['counts']
                verified+=row['sparse_matches']
            if j%(56*12)==0 or j+len(part)==len(ok):print(i,j+len(part),len(ok),verified,round(total/1e9,3),round(time.monotonic()-start,2),flush=True)
        assert verified==512 and np.isfinite(results).all() and np.min(count)>0
        stats=dict(url=h['url'],etag=h['etag'],index_sha256=sha(index.read_bytes()),selection=dynamic,
            time_bounds=[ticks[0],ticks[-1]],geometric_disagreement=err,n=len(ok),matched=verified,checksum_spans=spans,
            row_number_sha256=sha(ok.astype('<i8').tobytes()),min_rf=int(min(count)),max_rf=int(max(count)),
            direct_checks=len(errors),largest_error=float(max(errors)),bytes=sum(v['length'] for v in spans))
        return ok,ticks,results,z['Grid/Row/KCtr'],stats

def trial(q,i):
    src=q.sicd/'velocity.json'
    b=read(src)['trials'][str(i)]
    rc=np.array(b['source']['position_rc'])
    off=np.array(b['aperture']['static_fractional_offset'])
    file=q.sicd/f't{i}.npy'
    assert sha(file.read_bytes())==b['source']['chip']
    pixels=rc-np.asarray(read(file.with_suffix('.json'))['origin'])
    px=np.load(file,allow_pickle=False)[tuple(pixels.T)].astype(complex)
    ids,t,X,k,rep=chunks(q.folder,q.sicd,q.index,rc,off,i,q.limit)
    trace=q.folder/f'dense{i}.npz'
    if not trace.exists():write_npz(trace,rows=ids,ticks=t,X=X,k=k)
    with np.load(trace,allow_pickle=False) as saved:assert np.array_equal(saved['X'],X) and np.array_equal(saved['ticks'],t)
    rep['trace_sha256']=sha(trace.read_bytes())
    rep['complex_projection_sha256']=sha(X.astype('<c16').tobytes())
    dump(q.folder/f'record{i}.json',rep)
    sample=read(q.folder/f'fetch{i}_130147_512.json')
    idx=np.searchsorted(ids,sample['order'])
    tt=fit(X[idx,0,33:66],t[idx],k,1.65 if i==2 else .52)
    sparse=read(q.folder/'sample.json')['trials'][str(i)]
    np.testing.assert_allclose(tt['score'],sparse['primary']['score'],atol=1.e-10,rtol=0.)
    out={}
    for name,keep,band_index in [('full',slice(None),0),('even',ids%2==0,0),('odd',ids%2==1,0),('lower',slice(None),1),('upper',slice(None),2)]:
        nom,frac,opp=np.split(X[keep,band_index],3,axis=1)
        cal=check(px,nom.mean(axis=0))
        rev=check(px,opp.mean(axis=0))
        main=fit(frac,t[keep],k,1.65 if i==2 else .52)
        orig=fit(nom,t[keep],k,1.65 if i==2 else .52)
        out[name]=dict(calibration=cal,opposite=rev,primary=main,at_pixel=orig,n=len(nom))
        print(i,name,len(nom),cal['complex_match'],main['peak_hz'][0],main['score'][0],main['real_score'][0],
            main['beaten'],main['rms_mm'][0],main['frequency_check'],main['amplitude_check'],flush=True)
    record=dict(plan=PROTOCOL,test=i,code=sha(Path(__file__).read_bytes()),input_sha256=sha((q.folder/f'record{i}.json').read_bytes()),
        input_source=rep['url'],selection_sha256=sha(src.read_bytes()),parts=out)
    dump(q.folder/f'complete{i}.json',record)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['folder','sicd','index']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--limit',type=float,default=8.,help='maximum average MB/s per block, excluding retries')
    p.add_argument('--tests',nargs='+',type=int,default=[2,3])
    a=p.parse_args()
    with (a.folder/'full.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for i in a.tests:trial(a,i)

