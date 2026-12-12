"""Recover phase through one pass at fixed Capella image coordinates. Reads the full, public CPHD sequentially."""
from native import np,core,grid,getscene,C,fft,ROOT,digest,hann
from argparse import ArgumentParser
import json
from pathlib import Path
import hashlib
import time

PLAN=json.loads((ROOT/'motion-plan.json').read_bytes())
MAP=json.loads((ROOT/'native-transfer-plan.json').read_bytes())['frozen_map']


def checks():
    pins={}
    for row in (ROOT/'motion-plan.sha256').read_text().strip().splitlines():
        h,n=row.split()
        assert digest((ROOT/n).read_bytes())==h
        pins[n]=h
    return pins


def geographical(base,p):
    lat,lon,alt=base
    k=1-.0066943799901413165*np.sin(np.deg2rad(lat))**2
    r=np.pi/180*6378137
    return np.c_[lat+p[:,1]*k**1.5/(r*(1-.0066943799901413165)),lon+p[:,0]*np.sqrt(k)/(r*np.cos(np.deg2rad(lat))),alt+p[:,2]]


def positions():
    cfg=PLAN['Khufu']
    k2=PLAN['Khafre']
    xyz=np.array(json.loads((ROOT.parent/'khafre/protocol.json').read_bytes())['coordinates']['gpmp_nw_ne_se_sw'])
    en=xyz.mean(axis=0)-[500000,100000]
    z=k2['base']+k2['model_height']-cfg['origin'][2]
    shift=[(r*np.cos(a),r*np.sin(a),0.) for r in (8.,16.,24.,32.) for a in np.arange(8)*np.pi/4]
    d=np.array([(0.,0.,0.),*shift])
    sites=[cfg['King'],[0,0,cfg['top_m']],[*en,z],None]
    sites.extend([[0,cfg['edge_m']*.5*(1-h/cfg['ideal_m']),h] for h in cfg['stone_heights']])
    sites.append([0,cfg['forecourt_N_m'],0])
    targets=[]
    for site in sites:
        targets.append(geographical(cfg['origin'],d+site) if site is not None else geographical([29.97611,31.13083,225.],d))
    assert len(targets)==len(PLAN['sites'])
    return np.array(targets)


def arrangement(info):
    # the point projection from image RPC is not a surveyed reflector and remains locked even when dark.
    sc=info['sc']
    g=sc.g
    c=positions()
    geo=c.reshape(-1,3)
    rc=np.rint(sc.rpc(geo)).astype(int)
    lab=[f'{name}/{i}' for name in PLAN['sites'] for i in range(33)]
    assert len(rc)==len(lab)==8*33
    extra=grid(info,list(range(8)))['rc']
    refs=np.vstack([rc[::33],extra])
    bright=[]
    for q in refs:
        y=sc.read(q-[100,15],(201,31))
        ind=np.unravel_index(abs(y).argmax(),y.shape)
        bright.append(q-[100,15]+ind)
    rc=np.vstack([rc,extra,np.array(bright)])
    lab+=[f'surface/{i}' for i in range(8)]+[f'bright/{i}' for i in range(16)]
    assert len(lab)==len(rc)==288
    assert np.min(rc)>0 and np.all(rc<np.array([sc.im['rows'],sc.im['columns']]))
    native=rc-np.array(g['scene_reference_point_row_col'])[::-1]
    m=MAP[info['day']]
    a=(native[:,0]-m['az_lag'])*g['col_sample_spacing']/m['az_scale']
    r=(native[:,1]-m['range_lag'])*g['row_sample_spacing']
    xyz,_=core.ecef(c[:,0,:])
    lab+=['vacuum/'+v for v in PLAN['sites']]
    return dict(labels=lab,rc=rc.tolist(),az_m=a.tolist(),range_m=r.tolist(),center_ecef=xyz.tolist(),
        sites_lat_lon_hae=c.tolist(),n_image=len(rc),n_trace=len(lab))


def sample(spec,x):
    # Third-order interpolation of a baseband spectrum, before restoring the radio carrier.
    k=np.floor(x).astype(np.int32)
    assert abs(k).max()+3<spec.shape[1]//2
    a=x-k
    b=1-a
    j=np.arange(len(x))[:,None]
    return (spec[j,k-1]*(-a*b*(2-a)/6)+spec[j,k]*((1+a)*b*(2-a)/2)+
            spec[j,k+1]*((1+a)*a*(2-a)/2)+spec[j,k+2]*(-a*b*(1+a)/6))


def vacuum(source,xyz):
    out=np.zeros((len(source),len(xyz)))
    for n in (1,8):
        origin=source[:,n:n+3]
        out+=np.linalg.norm(origin[:,None,:]-xyz[None,:,:],axis=2)-np.linalg.norm(origin-source[:,14:17],axis=1)[:,None]
    return out


def recover(source,y,state,rc,half,bandwidth):
    lo,hi=rc
    f=state['carrier']
    df=state['step']
    count=len(source)
    p=np.arange(-half,half+1)
    n=fft.next_fast_len((2*half+1)*2)
    fc_shift=np.rint((1./state['b'][lo:hi]-1)*f/df).astype(int)
    center=fc_shift+y.shape[1]//2
    assert min(center)-half>=0 and max(center)+half<y.shape[1]
    full=np.zeros((count,n),np.complex64)
    idx=np.arange(count)[:,None]
    samples=y[idx,center[:,None]+p]
    band=hann(2*p*df/bandwidth).astype('f')
    full[:,p]=(samples[:,:,0].astype('f')+1j*samples[:,:,1].astype('f'))*(band/band.sum())
    interp=fft.ifft(full,axis=1,norm='forward',overwrite_x=True,workers=1)
    da=state['a'][lo:hi,None]; dr=state['b'][lo:hi,None]
    path=state['delta'][lo:hi,None]+2*(da*state['grid_a']+dr*state['grid_r'])
    distance=np.hstack([path,vacuum(source,state['xyz'])])
    vals=sample(interp,distance*(df*n/C))
    cycles=distance*(f+fc_shift*df)[:,None]
    cycles[:,:len(state['grid_r'])]-=2*f*state['grid_r']
    return (vals*state['w'][lo:hi,None]*np.exp((2j*np.pi/C)*cycles)).astype(np.complex64)


def start(args,day):
    pins=checks()
    info=getscene(args.work,args.root,args.raw,day)
    note=arrangement(info)
    day_index=['20240916','20241004'].index(day)
    key=['capella-cphd-sep','capella-cphd-oct'][day_index]
    item=json.loads((ROOT/'native-input.json').read_bytes())[day_index]
    assert info['layout']['stride']==264
    # Verify the index positions for the vectorized, read-only CPHD reader.
    row=info['layout']['measurements']
    assert [row[k]['offset'] for k in ['TxPos','RcvPos','SRPPos']]==[8,64,112]
    src=np.memmap(args.work/key/'pvp.bin',mode='r',dtype='>f8').reshape(-1,33)
    info.update(grid_a=np.array(note['az_m']),grid_r=np.array(note['range_m']),xyz=np.array(note['center_ecef']))
    band=info['sc'].im['processed_range_bandwidth']*.6
    half=int(np.ceil(.5*band/info['step']))
    plan=dict(day=day,utc_reference='(TxTime + RcvTime)/2, relative seconds',source=item,
        pins=pins,code=digest(Path(__file__).read_bytes()),geometry=note,bandwidth_hz=band,
        frequency_bin_error_bound_hz=info['step']/2,range_taper='Fixed width in RF, center rounded to the nearest available frequency bin. Third order interpolation of delay envelope.',
        valid=len(info['ix']),invalid=info['layout']['count']-len(info['ix']),order=4,aperture=info['note'])
    info['sc'].f.close()
    return plan,info,src,half


def extract(args,day):
    plan,info,pvp,half=start(args,day)
    out=args.out/day
    out.mkdir(parents=True,exist_ok=True)
    d=out/'layout.json'
    body=(json.dumps(plan,indent=2,allow_nan=False)+'\n').encode()
    if d.is_file() and d.read_bytes()!=body:raise RuntimeError('Work folder belongs to a different geometry or reader')
    d.write_bytes(body)
    if args.layout:return
    n=len(info['ix'])
    m=plan['geometry']['n_trace']
    path=out/'signals.npy'
    stored=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype='<c8',shape=(n,m))
    assert stored.shape==(n,m)
    t=out/'time.npy'
    if t.exists():assert np.array_equal(np.load(t,allow_pickle=False),info['t'])
    else:np.save(t,info['t'],allow_pickle=False)
    width=info['width']
    cursor=out/'verified.json'
    done=json.loads(cursor.read_bytes()) if cursor.exists() else []
    if done:
        assert all(a['end']==b['first'] for a,b in zip(done,done[1:])) and done[0]['first']==0
        for row in done:assert digest(stored[row['first']:row['end']].tobytes())==row['recovered']
    first=done[-1]['end'] if done else 0
    size=8192
    stop=n if args.blocks is None else min(n,first+size*args.blocks)
    begin=time.monotonic()
    with info['path'].open('rb') as raw:
        for i in range(first,stop,size):
            j=min(i+size,n)
            low=int(info['ix'][i]);high=int(info['ix'][j-1])+1
            raw.seek(info['off']+low*width*4)
            sha=hashlib.sha256()
            # Do not silently interpolate the eight invalid October pulses.
            a=i
            for p in range(low,high,64):
                b=min(p+64,high)
                last=int(np.searchsorted(info['ix'],b))
                data=raw.read((b-p)*width*4)
                assert len(data)==(b-p)*width*4
                sha.update(data)
                values=np.frombuffer(data,'>i2').reshape(-1,width,2)
                if last!=a:
                    ids=info['ix'][a:last]
                    selected=values if len(ids)==b-p else values[ids-p]
                    stored[a:last]=recover(pvp[ids],selected,info,(a,last),half,plan['bandwidth_hz'])
                a=last
            assert a==j and np.isfinite(stored[i:j]).all()
            stored.flush()
            done.append(dict(first=i,end=j,pulse_start=low,pulse_end_exclusive=high,signal=sha.hexdigest(),recovered=digest(stored[i:j].tobytes())))
            temp=out/'verified.partial'
            temp.write_text(json.dumps(done,indent=2)+'\n')
            temp.replace(cursor)
            print(day,j,'of',n,round(time.monotonic()-begin,2),'s',flush=True)
    if done and done[-1]['end']==n:
        assert all(a['pulse_end_exclusive']==b['pulse_start'] for a,b in zip(done,done[1:]))
        assert done[0]['pulse_start']==0 and done[-1]['pulse_end_exclusive']==plan['valid']+plan['invalid']
        with path.open('rb') as f:full=hashlib.file_digest(f,'sha256').hexdigest()
        record=dict(layout=plan,blocks=done,signal_array=full,time_array=digest(t.read_bytes()))
        (out/'complete.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        print('Complete',day,full,flush=True)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--raw',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--layout',action='store_true')
    ap.add_argument('--blocks',type=int)
    ap.add_argument('--days',nargs='+',default=['20240916','20241004'])
    args=ap.parse_args()
    for date in args.days:extract(args,date)

