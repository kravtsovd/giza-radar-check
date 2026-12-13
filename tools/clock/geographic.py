"""Refocus the two disjoint RF windows along explicit path hypotheses from the raw public CPHD.
https://github.com/kravtsovd/giza-radar-check/issues/22
Run after pull.py, two_band.py and chirp.py. The phase path is the only intended change.
"""
import hashlib,time
from pull import (np,ROOT,C,fft,start,sample,hann,core,vacuum,ArgumentParser,Path,json)
from direction import tree,CAP
from motion_io import DAYS
from motion_io import CENTERS,read,filehash,unpack
from two_band import lanes

SPEC=ROOT/'geographic-plan.json'
assert filehash(SPEC)=='8b48ec8d17401ccb464d9c815bc8dd5a988164144b6e00d3edeeccaa9f288ee4'
N=264
PATHS=('vacuum','plus','anchor')


def compare(path,rows):
    mn=path.min(axis=0)
    mx=path.max(axis=0)
    return dict(min=mn,max=mx,mean=path.mean(axis=0),span=mx-mn,rows=rows)


def build(args,day):
    meta,s,src,_=start(args,day)
    folder=args.work/'pass'/day
    base=read(folder/'complete.json')
    assert base['layout']==meta and filehash(folder/'time.npy')==base['time_array']
    bands=args.work/'bands'/day
    old=read(bands/'record.json')
    assert old['time']==base['time_array'] and old['sample_sha256']==filehash(bands/'bands.npy')
    y=np.load(bands/'bands.npy',mmap_mode='r',allow_pickle=False)
    n=len(s['ix'])
    assert y.shape==(n,N,2)
    geom=meta['geometry']
    xyz,_=core.ecef(np.array(geom['sites_lat_lon_hae']).reshape(N,3))
    assert np.max(abs(xyz[CENTERS]-s['xyz']))<1.e-6
    cols=tree(args.work,CAP[DAYS.index(day)])
    def field(k):
        spec=cols.find('PVP/'+k)
        assert spec.findtext('Format')=='F8'
        return src[s['ix'],int(spec.findtext('Offset'))]*C
    tropo=field('TDTropoSRP')
    iono=field('TDIonoSRP')
    assert np.all(iono==0) and np.all((tropo>5)&(tropo<7))
    def paths(a,b):
        pvp=src[s['ix'][a:b]]
        r=s['grid_r'][:N]
        h=s['grid_a'][:N]
        projected=s['delta'][a:b,None]+2*(s['b'][a:b,None]*r+s['a'][a:b,None]*h)
        point=vacuum(pvp,xyz)
        return projected,point,pvp
    mid=n//2
    u,v,_=paths(mid,mid+1)
    anchor=(u-v)[0]
    initial=mid//64*64
    path,point,e=paths(initial,initial+64)
    assert abs(path-point-anchor).max()<0.01
    z=meta['source']
    info=dict(plan=filehash(SPEC),code=filehash(Path(__file__)),day=day,previous=old['sample_sha256'],
              time=base['time_array'],motion_plan=filehash(ROOT/'motion-plan.json'),geometry_input=filehash(folder/'complete.json'),
              raw=z['source'],source_sha256=z['sha256'],targets=N,valid=n,bandwidth_hz=meta['bandwidth_hz'],
              paths=list(PATHS),tropo_range_m=[float(min(tropo)),float(max(tropo))],
              middle_index=mid,mid_offset_m=anchor.tolist(),anchor_error=float(abs(point[mid-initial]+anchor-path[mid-initial]).max()))
    return info,base,y,s,paths,tropo,anchor


def direct(z,weight,p,ratio,shift,ka,w,pick):
    # compare complex samples and absolute errors to the sum of coefficient magnitudes. A weak resultant should not magnify a roundoff check.
    ref=z[pick]*weight[pick]
    d=ratio[pick,CENTERS]
    phase=np.exp(2j*np.pi*d[:,None]*p[None,:])
    val=np.einsum('i,ji->j',ref,phase)*np.exp((2j*np.pi/C)*shift[pick,CENTERS])*w[pick]
    scale=abs(w[pick])*np.sum(abs(ref))
    assert scale>0
    delta=abs(val-ka[pick,CENTERS])/scale
    return float(delta.max())


def focus(y,a,b,s,spacing,distances,validate):
    # All three paths see the same raw bins, pulse amplitudes, shifted carrier and spatial interpolation. Oversample the three metric paths fourfold before cubic interpolation.
    f=s['carrier']
    df=s['step']
    width=spacing*.5
    proj=s['b'][a:b,None]
    half=int(np.ceil(width/(2*np.min(proj)*df)))+1
    p=np.arange(-half,half+1)
    n=fft.next_fast_len(4*len(p))
    out=np.empty((b-a,3,N,2),np.complex64)
    weights=s['w'][a:b]
    errs=[]
    prev=None
    for j,sign in enumerate((-1.,1.)):
        center=f+sign*width*.5
        index=np.rint((center/proj-f)/df).astype(int)
        samples=y.shape[1]//2+index+p
        assert samples.min()>=0 and samples.max()<y.shape[1]
        w=hann(((f+(index+p)*df)*proj-center)*2/width)
        if j==0:prev=np.where(w>0,samples,0).max(axis=1)
        else:assert np.all(np.where(w>0,samples,y.shape[1]).min(axis=1)>prev)
        w=w/w.sum(axis=1)[:,None]
        raw=y[np.arange(b-a)[:,None],samples]
        z=raw[:,:,0].astype('f')+1j*raw[:,:,1].astype('f')
        matrix=np.zeros((b-a,n),np.complex64)
        matrix[:,p]=z*w
        r=fft.ifft(matrix,axis=1,norm='forward',workers=1,overwrite_x=True)
        for k,d in enumerate(distances):
            delay=d*df/C
            shift=d*(f+df*index)-2*center*s['grid_r'][:N]
            val=sample(r,delay*n)*weights[:,None]*np.exp((2j*np.pi/C)*shift)
            out[:,k,:,j]=val
            if validate:
                errs.append(direct(z,w,p,delay,shift,val,weights,0))
    return out,errs


def run(args,day):
    info,base,prior,s,paths,tropo,anchor=build(args,day)
    folder=args.work/'ground'/day
    folder.mkdir(exist_ok=True,parents=True)
    rec=folder/'run.json'
    streams={}
    shape=(len(s['ix']),N,2)
    for path in PATHS:
        f=folder/(path+'.npy')
        assert not rec.exists() or f.exists()
        streams[path]=np.lib.format.open_memmap(f,mode='r+' if f.exists() else 'w+',dtype='<c8',shape=shape)
    done=[]
    if rec.exists():
        prior_run=read(rec)
        assert prior_run['setup']==info
        done=prior_run['processed']
    startat=time.monotonic()
    width=s['width']
    with s['path'].open('rb') as reader:
        for j,row in enumerate(base['blocks']):
            a=row['first']
            e=row['end']
            if j<len(done):
                assert done[j]['raw']==row['signal'] and all(hashlib.sha256(streams[path][a:e].tobytes()).hexdigest()==done[j][path] for path in PATHS)
                continue
            if args.stop and j>=args.stop:return
            reader.seek(s['off']+row['pulse_start']*width*4)
            h=hashlib.sha256()
            path_errors=[]
            time_errors=[]
            scores=[]
            match=None
            for first in range(row['pulse_start'],row['pulse_end_exclusive'],64):
                end=min(row['pulse_end_exclusive'],first+64)
                data=reader.read((end-first)*width*4)
                h.update(data)
                b=int(np.searchsorted(s['ix'],end))
                if b==a:continue
                z=np.frombuffer(data,'>i2').reshape(end-first,width,2)
                if b-a!=end-first:z=z[s['ix'][a:b]-first]
                plane,geo,pvp=paths(a,b)
                path_errors.append((geo-plane)[:,CENTERS])
                target=s['xyz']
                tm=np.linalg.norm(pvp[:,None,1:4]-target,axis=2)/C-(pvp[:,7]-pvp[:,0])[:,None]/2
                time_errors.append(tm)
                if match is None:
                    old,_=lanes(z,a,b,s,info['bandwidth_hz'])
                    match=np.linalg.norm(old-prior[a:b])/np.linalg.norm(old)
                    assert match<1.e-6
                    verify=True
                else:verify=False
                result,errs=focus(z,a,b,s,info['bandwidth_hz'],[geo,geo+tropo[a:b,None],geo+anchor],verify)
                scores.extend(errs)
                for n,path in enumerate(PATHS):streams[path][a:b]=result[:,n]
                a=b
            assert a==e and h.hexdigest()==row['signal']
            assert len(scores)==6 and np.max(scores)<.005
            block=dict(first=row['first'],end=e,raw=h.hexdigest(),direct_max=max(scores),prior_err=match,
                       delta_m=compare(np.vstack(path_errors),e-row['first']),
                       timing_s=compare(np.vstack(time_errors),e-row['first']))
            for path,stream in streams.items():
                stream.flush()
                data=stream[row['first']:e]
                assert np.isfinite(data).all()
                block[path]=hashlib.sha256(data.tobytes()).hexdigest()
            done.append(block)
            tmp=folder/'run.partial'
            tmp.write_text(json.dumps(dict(setup=info,processed=done),default=unpack,allow_nan=False,indent=1)+'\n')
            tmp.replace(rec)
            if j%8==0 or e==len(s['ix']):print(day,j+1,len(base['blocks']),e,match,max(scores),round(time.monotonic()-startat,1),flush=True)
    assert len(done)==len(base['blocks'])
    summary=dict(setup=info,run=filehash(rec),blocks=len(done),direct_error=max(r['direct_max'] for r in done),
                 image_error=max(r['prior_err'] for r in done),series={path:filehash(folder/(path+'.npy')) for path in PATHS})
    for test in ['delta_m','timing_s']:
        mn=np.min([r[test]['min'] for r in done],axis=0)
        mx=np.max([r[test]['max'] for r in done],axis=0)
        mean=sum(np.asarray(r[test]['mean'])*r[test]['rows'] for r in done)/info['valid']
        summary[test]=dict(min=mn,max=mx,span=mx-mn,mean=mean)
    dest=folder/'result.json'
    dest.write_text(json.dumps(summary,indent=1,default=unpack,allow_nan=False)+'\n')
    print(day,'filled',filehash(dest))


if __name__=='__main__':
    p=ArgumentParser()
    for name in ['work','root','raw']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--stop',type=int)
    p.add_argument('--day',choices=DAYS)
    args=p.parse_args()
    for day in ([args.day] if args.day else DAYS):run(args,day)

