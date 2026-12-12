"""Predict native angular SLC chips from contiguous public CPHD records. Refer to native-plan.json."""
from pathlib import Path
from argparse import ArgumentParser
import hashlib
import json
import sys
import math
from xml.etree import ElementTree as ET

import numpy as np
from scipy import fft,stats
from fetch import ROOT,digest,SOURCES
from timing import vectors
sys.path.insert(0,str(ROOT.parent/'replay'))
import slc_core as core

C=299792458.
H=.004
SHAPE=(4096,256)
A=np.arange(-24,25)*8
R=np.arange(-20,21)


def locked():
    pins={}
    for line in (ROOT/'native-plan.sha256').read_text().strip().splitlines():
        code,name=line.split()
        assert digest((ROOT/name).read_bytes())==code
        pins[name]=code
    return pins


def hann(x):
    return np.where(abs(x)<1,.5*(1+np.cos(x*np.pi)),0.)


def getscene(folder,metadata,raw,day):
    # calculate the slant plane from public image metadata, independently of the polar angle polynomial.
    ixday=['20240916','20241004'].index(day)
    f=SOURCES['metadata'][day]
    file=metadata/f['relative_path']
    assert digest(file.read_bytes())==f['sha256']
    sc=core.Scene(file.with_name(file.name.replace('_extended.json','.tif')))
    g=sc.g
    n=['capella-cphd-sep','capella-cphd-oct'][ixday]
    item,ix,tx,rx,field=vectors(n,folder)
    layout=item['layout']
    loc=folder/n
    xml=ET.parse(loc/'source.xml').getroot()
    for el in xml.iter():el.tag=el.tag.split('}')[-1]
    assert [xml.findtext(k) for k in ('Global/DomainType','Global/SGN','Data/SignalArrayFormat','Data/Channel/SignalArrayByteOffset')]==['FX','1','CI4','0']
    data=json.loads((ROOT/'native-input.json').read_bytes())[ixday]
    path=raw/data['file']
    assert path.stat().st_size==data['size_bytes'] and item['url']==data['source']
    with path.open('rb') as src:
        for prop,blob in item['parts'].items():
            src.seek(blob['offset'])
            assert digest(src.read(blob['bytes']))==blob['sha256']
    head=(loc/'header.bin').read_bytes().split(b'\x0c')[0].decode().splitlines()
    fields=dict(v.split(' := ',1) for v in head[1:] if ' := ' in v)
    off=int(fields['SIGNAL_BLOCK_BYTE_OFFSET'])
    width=int(xml.findtext('Data/Channel/NumSamples'))
    assert 4*width*layout['count']==int(fields['SIGNAL_BLOCK_SIZE'])
    assert 4*width*layout['count']+off<=data['size_bytes']
    # All three scalar frequency parameters are constant in these two products.
    def fixed(p):
        el=xml.find('PVP/'+p)
        assert el.findtext('Format')=='F8'
        z=np.memmap(loc/'pvp.bin','>f8','r').reshape((-1,layout['stride']//8))[:,int(el.findtext('Offset'))]
        assert np.all(z==z[0])
        return z[0]
    f0,step=fixed('SC0'),fixed('SCSS')
    assert width%2==0 and abs(f0+step*width/2-sc.collect['radar']['center_frequency'])<1.
    assert f0>=fixed('FX1')-1 and f0+(width-1)*step<=fixed('FX2')+1
    ref,r,col,up,normal=[np.array(g[k],float) for k in ['scene_reference_point_ecef','row_direction','col_direction','ground_plane_normal','slant_plane_normal']]
    u=np.zeros((len(ix),3))
    delta=np.zeros(len(ix))
    srp=field('SRPPos','X=F8;Y=F8;Z=F8;')[ix]
    for k in ('TxPos','RcvPos'):
        pos=field(k,'X=F8;Y=F8;Z=F8;')[ix]
        dr=ref-pos
        norm=np.linalg.norm(dr,axis=1)
        u+=.5*dr/norm[:,None]
        delta+=norm-np.linalg.norm(srp-pos,axis=1)
    proj=u-np.outer((np.einsum('ij,j->i',u,normal))/(up@normal),up)
    a,b=np.einsum('ij,j->i',proj,col),np.einsum('ij,j->i',proj,r)
    theta=np.arctan2(a,b)
    t=.5*(tx+rx)
    ideal=np.polynomial.polynomial.polyval(t,g['polar_angle_polynomial']['coefficients'])
    kd=np.polynomial.polynomial.polyval(theta,g['spatial_frequency_scale_factor_polynomial']['coefficients'])
    note=dict(max_angle_error_rad=float(max(abs(theta-ideal))),max_scale_error=float(max(abs(np.hypot(a,b)-kd))),
              looks=[float(theta[0]),float(theta[-1])],srp_distance_m=float(np.linalg.norm(ref-srp[0])),
              path_difference_m=[float(min(delta)),float(max(delta))],valid=len(ix),slc=f['url'],input=data['source'])
    print(day,note['max_angle_error_rad'],note['max_scale_error'],flush=True)
    assert note['max_angle_error_rad']<3e-6 and note['max_scale_error']<1e-5
    return dict(sc=sc,day=day,ix=ix,theta=theta,t=t,a=a,b=b,delta=delta,w=field('AmpSF')[ix],step=step,
                carrier=f0+step*width/2,path=path,off=off,width=width,layout=layout,note=note)


def grid(info,sites):
    cfg=json.loads((ROOT/'native-plan.json').read_bytes())
    p,q,h=cfg['center']
    east,north=np.array(cfg['sites_EN_m'])[sites].T
    a=np.deg2rad(p)
    w=1-.0066943799901413165*np.sin(a)**2
    m=np.pi/180*6378137
    coords=np.c_[p+north/(m*(1-.0066943799901413165)/w**1.5),
                 q+east/(m*np.cos(a)/np.sqrt(w)),np.full(len(east),h)]
    sc=info['sc']
    g=sc.g
    rc=np.rint(sc.rpc(coords)).astype(int)
    ref=np.array(g['scene_reference_point_row_col'])[::-1]
    dr=(rc[:,1:2]-ref[1]+R)*g['row_sample_spacing']
    da=(rc[:,0:1]-ref[0]+A)*g['col_sample_spacing']
    return dict(sites=sites,rc=rc,r=dr,a=da)


def look(sc,point,angle,sign,shift=(0,0),image=None):
    # Project the same angular band on the Cartesian image spectrum.
    if image is None:
        y=sc.read(np.array(point)-np.array(SHAPE)//2,SHAPE)
        image=fft.fft2(y,workers=1)
    g=sc.g
    ka=fft.fftfreq(SHAPE[0],g['col_sample_spacing'])[:,None]
    kr=fft.fftfreq(SHAPE[1],g['row_sample_spacing'])[None,:]
    kr0=2*sc.collect['radar']['center_frequency']/C
    theta=np.arctan2(sign*ka,kr0+sign*kr)
    band=sc.im['processed_range_bandwidth']*.60/C
    mask=hann((theta-angle)/H)*hann(kr/band)
    z=fft.ifft2(image*mask.astype('f'),workers=1)
    return z


def cut(z,shift=(0,0)):
    return z[(A+shift[0]+SHAPE[0]//2)[:,None],R+shift[1]+SHAPE[1]//2].astype('D')


def srange(values,fc,df,mid,bw):
    # Keep an even frequency grid. A linear interpolation near the center uses the true RF phase separately.
    count,width=values.shape
    length=fft.next_fast_len(2*width)
    k=np.arange(width)-width//2
    rf=fc+k*df
    weight=hann((rf*mid-fc)*2/bw).astype('f')
    assert weight[0]==0 and weight[-1]==0
    spec=np.zeros((count,length),np.complex64)
    spec[:,k%length]=values*weight/float(weight.sum())
    return fft.ifft(spec,axis=1,overwrite_x=True,norm='forward',workers=1)


def raw_view(info,z,angle):
    st=info
    use=np.where(abs(st['theta']-angle)<H)[0]
    idx=st['ix'][use]
    assert len(use)>500 and np.all(np.diff(idx)>0)
    data=np.memmap(st['path'],dtype='>i2',mode='r',offset=st['off'],
                   shape=(st['layout']['count'],st['width'],2))
    bw=st['sc'].im['processed_range_bandwidth']*.6
    mid=float(.5*(max(st['b'][use])+min(st['b'][use])))
    out=np.zeros((2,len(z['sites']),len(A),len(R)),complex)
    fc=st['carrier']
    azweights=hann((st['theta'][use]-angle)/H)*st['w'][use]
    sha=hashlib.sha256()
    for offset in range(0,len(use),48):
        j=use[offset:offset+48]
        m=st['ix'][j]
        raw=data[m]
        sha.update(raw.tobytes())
        vals=raw[:,:,0].astype('f')+1j*raw[:,:,1].astype('f')
        prof=srange(vals,fc,st['step'],mid,bw)
        na=2*st['a'][j,None,None]*z['a'][None,:,:]
        nr=2*st['b'][j,None,None]*z['r'][None,:,:]+st['delta'][j,None,None]
        distance=(na[:,:,:,None]+nr[:,:,None,:])
        u=distance*(prof.shape[1]*st['step']/C)
        assert np.max(abs(u))<prof.shape[1]//2-2
        lo=np.floor(u).astype(np.int32)
        frac=u-lo
        phasea=np.exp((2j*np.pi*fc/C)*na)
        phaser=np.exp((2j*np.pi*fc/C)*(nr-2*z['r'][None,:,:]))
        wt=azweights[offset:offset+len(j)]
        ii=np.arange(len(j))[:,None,None,None]
        for side,sign in enumerate([1,-1]):
            env=prof[ii,sign*lo]*(1-frac)+prof[ii,sign*(lo+1)]*frac
            y=env*phasea[:,:,:,None]*phaser[:,:,None,:]
            out[side]+=np.einsum('t,tijk->ijk',wt,y)
            phasea=phasea.conj()
            phaser=phaser.conj()
    summary=dict(start=int(idx[0]),end=int(idx[-1]),valid=len(use),bytes=len(use)*st['width']*4,
                 intervals=1+int(sum(np.diff(idx)!=1)),sha256=sha.hexdigest(),mean_range_factor=mid,
                 max_range_filter_mismatch_hz=float(max(abs(st['b'][use]/mid-1))*fc),
                 seconds=[float(st['t'][use[0]]),float(st['t'][use[-1]])])
    return out/azweights.sum(),summary


def coh(y,z):
    return float(abs(np.vdot(y,z))/np.linalg.norm(y)/np.linalg.norm(z))


def compare(info,sites,angle,folder,task):
    sc=info['sc']
    g=sc.g
    z=grid(info,sites)
    by,summary=raw_view(info,z,angle)
    results=[]
    for k,site in enumerate(sites):
        rc=z['rc'][k]
        img=fft.fft2(sc.read(rc-np.array(SHAPE)//2,SHAPE),workers=1)
        for path,pattern in zip((1,-1),by[:,k]):
            for sign in (1,-1):
                base=look(sc,rc,angle,sign,image=img)
                y=pattern if path==sign else pattern.conj()
                ref=cut(base)
                wrong=coh(y,cut(look(sc,rc,-angle,sign,image=img))) if angle!=0 else None
                shifts=[(-round(8/g['col_sample_spacing']),0),(round(8/g['col_sample_spacing']),0),
                        (0,-round(8/g['row_sample_spacing'])),(0,round(8/g['row_sample_spacing']))]
                off=[coh(y,cut(base,v)) for v in shifts]
                c=coh(y,ref)
                r=float(stats.spearmanr(abs(y).ravel(),abs(ref).ravel()).statistic)
                alt=by[int(path==1),k]
                if -path!=sign:alt=alt.conj()
                bad=coh(alt,ref)
                passed=c>=.55 and r>=.55 and min(c-max(off),c-bad,c-(wrong or 0))>0
                results.append(dict(site=int(site),center=rc.tolist(),angle=angle,day=info['day'],
                    path=path,slc=sign,coherence=c,rho=r,opposite=wrong,displaced=off,
                    reverse=bad,passes=passed))
                if folder is not None:
                    np.savez_compressed(folder/f"{task}_{info['day']}_{angle}_{site}_{path}_{sign}.npz",
                                        patch=y,look=ref)
    return dict(raw=summary,rows=results)


def run(args):
    lock=locked()
    runs=[]
    if args.save:
        args.save.mkdir(exist_ok=True,parents=True)
    if args.train:
        dates=['20240916']
        tests=[(0.,[0,2,4,6])]
    else:
        train=json.loads(args.selection.read_bytes())
        assert train['kind']=='train' and train['pins']==lock
        assert train['winner']['median']>=.55
        dates=['20240916','20241004']
        tests=[(angle,[1,3,5,7]) for angle in [-.06,.06]]
    for day in dates:
        info=getscene(args.work,args.root,args.raw,day)
        for angle,sites in tests:
            run=compare(info,sites,angle,args.save,'train' if args.train else 'test')
            run.update(metadata=info['note'],day=day,angle=angle)
            runs.append(run)
            print(day,angle,run['raw']['valid'],flush=True)
        info['sc'].f.close()
    result=dict(kind='train' if args.train else 'test',pins=lock,code=digest(Path(__file__).read_bytes()),runs=runs)
    def select(rows,a,b):
        return [v for v in rows if (v['path'],v['slc'])==(a,b)]
    if args.train:
        lst=[]
        for a in (1,-1):
            for b in (1,-1):
                v=select(runs[0]['rows'],a,b)
                c=[r['coherence'] for r in v]
                lst.append(dict(path=a,slc=b,median=float(np.median(c)),individual=c))
                print(a,b,np.round(c,5),flush=True)
        result.update(winner=max(lst,key=lambda r:r['median']),ranking=lst)
    else:
        q=train['winner']
        rows=[select(u['rows'],q['path'],q['slc']) for u in runs]
        hits=[sum(r['passes'] for r in group) for group in rows]
        result.update(selection=digest(args.selection.read_bytes()),held=rows,passes=hits,gate=min(hits)>=3)
        print('Held by block',hits,flush=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--raw',type=Path,required=True)
    action=ap.add_mutually_exclusive_group(required=True)
    action.add_argument('--train',action='store_true')
    action.add_argument('--selection',type=Path)
    ap.add_argument('--save',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    run(ap.parse_args())


