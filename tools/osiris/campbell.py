"""Campbell comparison against the X50 result from 12 December.

Source: https://www.accadradinuovo.com/Lab/giza_sar_verifica_en.html#pozzo-fine
Archive: precision_map.DIRECT. Read only numeric inputs, rule and comparison data.
The source omits the aligned index file. We can test the missing coordinates
by regenerating all seven lines from the image and matching its posted digest.
"""
# the horizontal image correction applies to sampling only. Keep unshifted positions in the orbital calculation.
from pathlib import Path
import argparse, hashlib, io, json, zipfile
import x50 as x
from x50 import np
import focus, precision, precision_map as guide

STEP = {'A':.01,'G':.0001}
OFFSETS = [0,-120,-80,-40,40,80,120]
def digest(data):
    return hashlib.sha256(data).hexdigest()

def plain(q):
    if isinstance(q,np.ndarray):return q.tolist()
    if isinstance(q,np.generic):return q.item()
    raise TypeError(type(q))

def write(name,data):
    name.write_text(json.dumps(data,default=plain,allow_nan=False,indent=2)+'\n')

def orbit(sc,geo):
    p = sc.properties
    sat = p['iceye:orbit_states']
    tc = (x.seconds(p['start_datetime'])+x.seconds(p['end_datetime']))/2
    times = [x.seconds(s['time'])-tc for s in sat]
    def interp(field):
        return np.array([np.interp(0.,times,y) for y in np.array([s[field] for s in sat]).T])
    vel = interp('velocity')
    look = interp('position') - x.xyz(geo)
    los = x.unit(look)
    up = x.unit(x.xyz(x.ORIGIN+[0,0,1])-x.xyz(x.ORIGIN))
    across = np.linalg.norm(vel-(los@vel)[:,None]*los,axis=1)
    return .0807*np.linalg.norm(look,axis=1)*np.sqrt(1-(los@up)**2)/(2*across)

def layout(sc,f):
    geo=json.loads(f.read('campbell/geometria.json'))
    tie=json.loads(f.read('campbell/ponte.json'))
    lon,lat,h=geo['punto_lon_lat_HAE']
    g=1-x.ECC2*np.sin(np.radians(lat))**2
    metres=np.radians(np.array([(x.WGS84/g**.5+h)*np.cos(np.radians(lat)),x.WGS84*(1-x.ECC2)/g**1.5+h]))
    az=np.radians(geo['proposta_azimut_gradi'])
    basis=np.array([[np.sin(az),np.cos(az)],[-np.cos(az),np.sin(az)]])
    shift=np.array(tie['scarto_locale_EN_m'])
    assert OFFSETS[1:]==tie['parallele_m']
    refs=np.linspace(-30,30,10)
    positions=np.r_[np.arange(-30,31),refs,refs]
    offsets=np.repeat([0,-5,5],[61,10,10])
    pts={}
    scales={}
    for d in OFFSETS:
        en=np.column_stack([positions,d+offsets])@basis
        llh=lambda en:np.column_stack([(en/metres+[lon,lat])[:,::-1],np.full(len(en),h)])
        projected=sc.rpc(llh(en+shift))
        if not d:
            center=projected[30]
            assert np.max(abs(center-tie['proposta_RC']))<1.e-5
        pts[d]=np.rint(projected).astype('<i8')
        scales[d]=orbit(sc,llh(en[:61]))
    buf=io.BytesIO()
    np.savez(buf,centrale=pts[0],controlli=np.stack([pts[d] for d in OFFSETS[1:]]))
    checksum=digest(buf.getvalue())
    def ledger(k):
        member=next(s for s in f.namelist() if s.startswith('campbell/esiti_'+k+'_') and s.endswith('/controlli.json'))
        info=json.loads(f.read(member))
        return info['sha256']['campbell/centri_allineati.npz']
    expected=ledger('A')
    summary=dict(archive=guide.DIRECT,archive_sha256=guide.PACKAGE,layout_expected=expected,layout_recovered=checksum,
                 aligned_center=center,aligned_rc=pts[0][30],recovered_coordinates=sum(len(t) for t in pts.values()),
                 verified=(checksum==expected==ledger('G')),azimuth_deg=geo['proposta_azimut_gradi'],
                 shift_E_N_m=shift,center_scale_s=scales[0][30],spacing=sc.spacing[::-1])
    print('layout',checksum,expected,summary['verified'],center,flush=True)
    if not summary['verified']:raise ValueError('could not verify recovered sampling coordinates')
    return pts,scales,summary


def bank(sc,rc):
    pts=rc[:,::-1]
    prf=float(sc.properties['iceye:processing_prf'])
    # Two 850-bin looks separated by two Hz. One 2552-bin spectrum covers all 1701 pairs.
    first=np.array([-1275.5,-1273.5])
    lo,hi=pts[:,1].min()-64,pts[:,1].max()+64
    image=x.read_strip(sc,lo,hi)
    spectrum,err=x.spectrum(image,prf,first[0],first[1]+2549)
    assert spectrum.shape==(2552,hi-lo)
    info=dict(pts=pts,lo=lo,first=first,prf=prf)
    return info,[spectrum[:-2],spectrum[2:]],err

def summary(m):
    assert m.shape==(61,98)
    i,j=np.unravel_index(m.argmax(),m.shape)
    peak=m[i,j]
    a,b,c=[m[start:start+11].sum(dtype=float) for start in [25,3,47]]
    band=(guide.DEPTH>=13.25)&(guide.DEPTH<=19.25)
    rolls=np.convolve(m[25:36].sum(axis=0,dtype=float),np.ones(13),'valid')
    exempt=np.convolve(band.astype(int),np.ones(13),'valid')==0
    ok=(a>0 and a>=2*max(b,c) and 25<=i<=35)
    return dict(passes=bool(ok),peak=peak,point=i if peak else None,depth_m=guide.DEPTH[j] if peak else None,
                mass=a,west=b,east=c,cells=np.count_nonzero(m),center_cells=np.count_nonzero(m[25:36]),
                historic_mass=m[25:36,band].sum(dtype=float),largest_other=float(rolls[exempt].max()))

def compare(result,member,f):
    if member.endswith('.npy'):
        m=np.load(io.BytesIO(f.read(member)),allow_pickle=False)
        assert m.shape==result.shape
        return dict(source=member,nonzero=np.count_nonzero(m),mask_errors=np.count_nonzero((m>0)!=(result>0)),
                    max_abs_change=np.abs(m-result).max())
    reference=json.loads(f.read(member))['controlli']
    return reference

def measure(sc,scale,k,raw,tag,f):
    delta=16.193/(.746*sc.properties['iceye:processing_prf'])
    y=focus.correct(dict(raw=raw,spacing=sc.spacing[::-1]))
    assert y.shape==(61,1701)
    maps,checks=focus.focus(y,scale,delta,w=1300,z=guide.DEPTH,ratios=(.3,),positions=(5,10),check=True)
    out={k:summary(m) for k,m in maps.items()}
    out.update(signal_median_mm=1000*np.median(abs(y)),delta_s=delta,scale_range=[scale.min(),scale.max()],
               max_real_fit_difference=max(checks))
    match=next(n for n in f.namelist() if n.startswith('campbell/esiti_'+k+'_') and n.endswith('centrale_mappa.npy'))
    if tag=='0':
        out['archive']=compare(maps['b0.3_p10'],match,f)
    else:
        control=compare(None,match.replace('centrale_mappa.npy','controlli.json'),f)
        current=control['parallela_'+tag]
        out['archive']=dict(reported_positive=current['esito'],peak=current['picco'],central_mass=current['somma_centrale'],
                            peak_location=current['posizione'],peak_depth=current['z_m'])
    return out

def run(args):
    folder=args.work
    folder.mkdir(exist_ok=True,parents=True)
    x.check(args.archive,guide.PACKAGE)
    sc=x.scene(args.iceye)
    try:
        with zipfile.ZipFile(args.archive) as f:
            lines,scales,log=layout(sc,f)
            write(folder/'layout.json',log)
            for d in args.offsets:
                name=str(d)
                inputs=None
                for kind,grid in STEP.items():
                    target=folder/f'line_{name}_{kind}.npz'
                    seal=target.with_suffix('.sha256')
                    if not target.exists():
                        if inputs is None:inputs=bank(sc,lines[d])
                        info,spectrum,err=inputs
                        trace,audit=precision.trace(info,spectrum,2.,850,context_step=grid)
                        assert audit['grid_disagreements']==audit['context_disagreements']==0
                        audit.update(max_dft_error=err)
                        tmp=target.with_suffix('.tmp.npz')
                        np.savez_compressed(tmp,raw=trace,metadata=json.dumps(audit),rc=lines[d],scale=scales[d])
                        tmp.replace(target)
                        with seal.open('x') as s:s.write(digest(target.read_bytes())+'  '+target.name+'\n')
                    x.check(target,seal.read_text().split()[0])
                    with np.load(target,allow_pickle=False) as state:
                        assert np.array_equal(state['rc'],lines[d])
                        assert np.allclose(state['scale'],scales[d],rtol=1e-12)
                        out=measure(sc,scales[d],kind,state['raw'],name,f)
                        out.update(tracking=json.loads(str(state['metadata'])),offset_m=d,bank=kind,
                                   trace_sha256=seal.read_text().split()[0],layout_sha256=log['layout_recovered'])
                    write(folder/f'line_{name}_{kind}.json',out)
                    print('Campbell',d,kind,json.dumps(out['b0.3_p10'],default=plain),flush=True)
    finally:
        sc.f.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for label in ('work','archive','iceye'):parser.add_argument('--'+label,required=True,type=Path)
    parser.add_argument('--offsets',nargs='*',type=int,default=[0],choices=OFFSETS)
    run(parser.parse_args())

