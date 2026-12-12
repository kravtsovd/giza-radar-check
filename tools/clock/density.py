"""Swap pulse selections, holding the coordinate, level, frequency and acoustic phase fixed. See density-plan.json."""
import hashlib
from xml.etree import ElementTree
from apex import PLAN,ROWS,HERE,build,project,transfer,assess,finger,json,save,C,np,ArgumentParser,Path,TemporaryDirectory
from apex_data import read,sha
from apex_reference import ecef,range_match

P=HERE/'density-plan.json'
RULES=read(P)
def shifted(folder,row,other):
    # analysis Rebuild an independent historical-style byte ledger before sending a new schedule to the unmodified reader.
    own=np.asarray(row['shaped_ids'])
    shape=np.array(other['shaped_ids'])[0]
    center=(own[:,0]+own[:,-1])/2
    ids=np.rint(center[:,None]+(shape-(shape[0]+shape[-1])/2)).astype('>i8')
    assert np.max(abs((ids[:,0]+ids[:,-1])/2-center))<=.5
    assert len(np.unique(ids))==ids.size
    file=folder/row['product']
    data={}
    with file.open('rb') as f:
        def record(name,off,n):
            f.seek(off);v=f.read(n)
            assert len(v)==n
            data[name]=[name,int(off),int(n),file.stat().st_size,sha(v)]
            return v
        h=record('header',0,1024).split(b'\x0c')[0].decode().splitlines()
        off={k:int(x) for k,x in [y.split(' := ') for y in h[1:]] if k.endswith(('_BYTE_OFFSET','_SIZE'))}
        root=ElementTree.fromstring(record('xml',off['XML_BLOCK_BYTE_OFFSET'],off['XML_BLOCK_SIZE']))
        for el in root.iter():el.tag=el.tag.split('}')[-1]
        assert root.findtext('Data/SignalArrayFormat')=='CI4'
        size=4*int(root.findtext('Data/Channel/NumSamples'))
        stride=int(root.findtext('Data/NumBytesPVP'))
        start=off['PVP_BLOCK_BYTE_OFFSET']+int(root.findtext('Data/Channel/PVPArrayByteOffset'))
        first=int(ids.min());n=int(ids.max()-first+1)
        record(f'pvp-{first}-{n}',start+stride*first,stride*n)
        origin=off['SIGNAL_BLOCK_BYTE_OFFSET']+int(root.findtext('Data/Channel/SignalArrayByteOffset'))
        for i in ids.flat:record(f'signal-{i}',origin+int(i)*size,size)
    fp=sha(json.dumps([data[k] for k in sorted(data)],separators=(',',':')).encode())
    temp={**row,'id':row['id']+'-counterpart','shaped_ids':ids.tolist(),'ids_sha256':sha(ids.tobytes()),
          'fingerprint':{'selected_parts_sha256':fp,'expected_selected_parts':len(data)}}
    return temp

def calibrate(folder,row,kernel):
    from apex_data import load,taper
    from scipy.fft import next_fast_len
    from apex_reference import ecef
    shape,raw,fields,fp=load(folder,row)
    location=ecef([row['target']],PLAN['origin'])
    delays=np.zeros(len(raw))
    for k in ('TxPos','RcvPos'):
        delays+=np.linalg.norm(fields[k]-location,axis=1)-np.linalg.norm(fields[k]-fields['SRPPos'],axis=1)
    delays/=C
    n=raw.shape[1];nfft=next_fast_len(4*n)
    lo=np.empty(len(raw),int);hi=lo.copy();fc=np.zeros(len(raw))
    base=np.empty((len(raw),1),complex)
    for j,y in enumerate(raw):
        g={k:v[j] for k,v in fields.items()}
        sc,df=g['SC0'],g['SCSS']
        x=sc+df*np.arange(n)
        l,h=np.searchsorted(x,[g['FX1'],g['FX2']])
        h+=int(h<n and g['FX2']==x[h])
        lo[j]=l;hi[j]=h;fc[j]=x[(l+h)//2]
        sig=y[:,0].astype(float)+1j*y[:,1].astype(float)
        kernel(sig,taper(h-l),l,h,sc,df,nfft,1,g['AmpSF'],delays[j],delays[j],0.,
               np.array([0],np.int32),np.zeros(1),1,base[j])
    s=dict(real=base[:,0],shape=shape,time=fields['TxTime'].reshape(shape),carrier=fc.reshape(shape),
        df=fields['SCSS'],nfft=nfft,lo=lo,hi=hi,delay=delays,identity=fp,reference=row['gain'])
    return s,raw,fields

def check(s,raw,fields,row,d):
    pos=ecef([row['target']],PLAN['origin'])
    excitation=s['reference']*transfer(s,d)
    err=[]
    for j in [0,len(raw)//2,len(raw)-1]:
        g={k:v[j] for k,v in fields.items()}
        y=raw[j,:,0].astype(float)+1j*raw[j,:,1].astype(float)
        idx=slice(s['lo'][j],s['hi'][j])
        f=g['SC0']+g['SCSS']*np.arange(len(y))
        for k in [0,1]:
            value=y.copy()
            value[idx]+=s['reference']/g['AmpSF']*np.exp(2j*np.pi*f[idx]*(s['delay'][j]+.002*d[j,k]/C))
            observed=range_match(value,g,pos,1)[0][0]
            err.append(abs(observed-s['real'][j]-excitation[j,k])/s['reference'])
    assert max(err)<2e-7
    return max(err)

def readout(s,t0,gain,phi):
    waveform=.1*np.cos(4*np.pi*(s['time'].ravel()-t0))
    d=np.column_stack([np.zeros(len(waveform)),waveform])
    Y=s['real'][:,None]+gain*np.exp(1j*phi)*transfer(s,d)
    r=assess(s,2.,Y,np.array([.1]),d)
    return {k:(v[0] if np.ndim(v) else v) for k,v in r.items()}

def subset(s,n,offset):
    ix=np.arange(len(s['real'])).reshape(s['shape'])[:,offset::96//n]
    assert ix.shape[1]==n
    out={**s,'shape':ix.shape}
    for k in ('real','df','lo','hi','delay','time','carrier'):
        a=s[k].ravel()[ix]
        out[k]=a if k in ('time','carrier') else a.ravel()
    return out

def one(folder,index,kernel,prior):
    row=ROWS[index];other=ROWS[(index+4)%8]
    assert row['product']==other['product']
    nominal=project(folder,row,kernel)
    alt=shifted(folder,row,other)
    new,raw,fields=calibrate(folder,alt,kernel)
    t0=float(nominal['time'].mean());gain=row['gain']
    angles=np.c_[new['delay']*0,.1*np.cos(4*np.pi*(new['time'].ravel()-t0))]
    fft_err=check(new,raw,fields,row,angles)
    group={};carrier={};sampling=[]
    ref=prior['blocks'][index]
    assert ref['id']==row['id']
    for name,s in [('original',nominal),('replacement',new)]:
        width=s['shape'][1]
        r=readout(s,t0,gain,0.)
        if name=='original':
            for k in ('R2','amplitude_mm','coherence','best_hz','passes'):
                assert abs(float(r[k])-float(ref['main'][k][-1]))<1e-6
        group[width]=dict(original=(name=='original'),observed_median=np.median(abs(s['real'])),primary=r,
               ids_sha256=row['ids_sha256'] if name=='original' else alt['ids_sha256'],raw=s['identity'])
        carrier[width]=[]
        for db in RULES['gain_db']:
            values=[readout(s,t0,gain*10**((db-20)/20),i*np.pi/4) for i in range(8)]
            carrier[width].append(dict(db=db,passed=sum(int(v['passes']) for v in values),phase_mask=[v['passes'] for v in values]))
        if width==96:
            for n in RULES['pulses']:
                tests=[readout(subset(s,n,o),t0,gain,0.) for o in range(96//n)]
                sampling.append(dict(n=n,passed=sum(int(t['passes']) for t in tests),total=len(tests),
                       R2=[t['R2'] for t in tests],stationary=[t['stationary_mm'] for t in tests]))
    print(row['id'],[(k,g['primary']['passes']) for k,g in group.items()],flush=True)
    return dict(id=row['id'],gain=gain,tx_origin=t0,groups=group,subsets=sampling,contrast=carrier,fft_max_error=fft_err,
           median_ratio=np.median(abs(new['real']))/np.median(abs(nominal['real'])),
           mean_time_difference_ms=(new['time'].mean()-t0)*1000)

def summary(blocks):
    dense=[b['groups'][96]['primary'] for b in blocks]
    sparse=[b['groups'][8]['primary'] for b in blocks]
    win=sum(int(q['R2']>p['R2']) for q,p in zip(dense,sparse))
    count=lambda a:sum(int(x['passes']) for x in a)
    gain=count(dense)-count(sparse)
    sub=[]
    for i,n in enumerate(RULES['pulses']):
        z=[q['subsets'][i] for q in blocks]
        sub.append(dict(pulses=n,passed=sum(v['passed'] for v in z),total=sum(v['total'] for v in z),
               average_fit=np.mean([np.mean(v['R2']) for v in z]),average_stationary=np.mean([np.mean(v['stationary']) for v in z])))
    contrast=[]
    for i,db in enumerate(RULES['gain_db']):
        contrast.append(dict(db=db,total=64,passed={k:sum(b['contrast'][k][i]['passed'] for b in blocks) for k in (8,96)}))
    return dict(eight=count(sparse),ninety_six=count(dense),higher_R2=win,passes=win>=7 and gain>=4,
            median_R2=[np.median([r['R2'] for r in x]) for x in (sparse,dense)],subsets=sub,contrast=contrast,
            max_fft_error=max(r['fft_max_error'] for r in blocks))

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--capella-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    for f,h in RULES['prior'].items():assert finger(HERE/f)==h
    with TemporaryDirectory() as tmp:
        kernel=build(tmp)
        prior=read(HERE/'apex-response.json')
        blocks=[one(args.capella_dir,q,kernel,prior) for q in range(8)]
    obj=dict(plan=finger(P),source=RULES['source'][0],code=finger(Path(__file__)),summary=summary(blocks),blocks=blocks,
           note='Changing pulse count also changes pulse placement and weighting. These positions share data. This controlled perturbation says nothing about whether any actual target moves.')
    args.out.write_text(json.dumps(obj,default=save,allow_nan=False,indent=1)+'\n')
    print(finger(args.out))

