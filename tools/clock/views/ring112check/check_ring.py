#!/usr/bin/env python3
"""Independent bounds and exact Euclidean waveform checks. No radar samples."""
import argparse
from decimal import Decimal as D, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from urllib.request import Request, urlopen
from xml.etree import ElementTree

import mpmath as mp
import numpy as np

C = 299792458
CAP = 10**10
RMIN = D(1000)
P = D('3.141592653589793238462643383279503')
SIZES = (3,5,9,17,25,33,41,49,65)
RADII = (1,10)
PLAN = 'https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7689012203'


def atan_sum(d,n):
    return sum(Fraction((-1)**k,(2*k+1)*d**(2*k+1)) for k in range(n))


def rigorous_bound(radius_mm,N):
    # Machin's identity with upper/lower alternating-series sums certifies this pi upper bound.
    assert 16*atan_sum(5,25)-4*atan_sum(239,12) < Fraction(P)
    rho = D(radius_mm)/1000
    s = (N+1)//2
    g = 4*math.pi*CAP*float(rho)/C
    lo,hi = 1.,float(RMIN/rho)
    for _ in range(70):
        v = (lo+hi)/2
        deriv = g*(v+1/v)/2-s-1/(v-1)
        if deriv < 0:
            lo = v
        else:
            hi = v
    v0 = D(str(round((lo+hi)/2,4)))
    assert 1<v0<RMIN/rho
    with localcontext() as ctx:
        ctx.prec=80
        ctx.rounding=ROUND_CEILING
        hi_inverse = 1/v0
        gamma = 4*P*CAP*rho/C
        linear_factor = P**2/2*(gamma**2+gamma*(1+rho/(RMIN-rho)))
        ctx.rounding=ROUND_FLOOR
        lo_inverse = 1/v0
        low_denom = v0**s*(1-hi_inverse)
        ctx.rounding=ROUND_CEILING
        x = gamma*(v0-lo_inverse)/2
        # Decimal.exp is correctly rounded to nearest. One outward step is conservative.
        upper = 4*x.exp().next_plus()/low_denom
        lin = linear_factor/(N*N)
    return dict(N=N,contour_v=float(v0),signed_bound_upper=str(upper),
                positive_linear_bound_upper=str(lin),positive_linear_factor_upper=str(linear_factor))


def get(url,offset,count):
    assert url.startswith('https://capella-open-data.s3.us-west-2.amazonaws.com/')
    assert 0<count<4_500_000
    a=offset
    end=a+count-1
    with urlopen(Request(url,headers={'Range':f'bytes={a}-{end}'}),timeout=18) as f:
        assert f.status==206 and f.headers['Content-Range'].startswith(f'bytes {a}-{end}/')
        raw=f.read(count+1)
    assert len(raw)==count
    return raw


def source(url):
    h={k:int(v) for k,v in re.findall(r'(\w+) := (\d+)',get(url,0,1024).decode('ascii'))}
    raw=get(url,h['XML_BLOCK_BYTE_OFFSET'],h['XML_BLOCK_SIZE'])
    root=ElementTree.fromstring(raw)
    for el in root.iter():
        el.tag=el.tag.rsplit('}',1)[-1]
    return dict(url=url,offset=h['PVP_BLOCK_BYTE_OFFSET'],signal=h['SIGNAL_BLOCK_BYTE_OFFSET'],
                stride=int(root.findtext('Data/NumBytesPVP')),bins=int(root.findtext('Data/Channel/NumSamples')),
                at={el.tag:int(el.findtext('Offset')) for el in root.find('PVP')},
                xml_sha256=sha256(raw).hexdigest())


def unit(v):
    return v/np.linalg.norm(v,axis=-1,keepdims=True)


def load_geometry(src, image):
    start,count = image['first'],image['count']
    offset = src['offset']+start*src['stride']
    size = count*src['stride']
    assert offset+size<=src['signal']
    raw=get(src['url'],offset,size)
    a=np.frombuffer(raw,dtype='>f8').reshape(count,src['stride']//8)

    def field(k,num):
        j=src['at'][k]
        return a[:,j:j+num].astype(float)

    ref=field('SRPPos',3).mean(axis=0)
    tx,rx=field('TxPos',3)-ref,field('RcvPos',3)-ref
    mid=count//2
    up=unit(ref/np.array([1,1,(1-1/298.257223563)**2]))
    view=unit(-tx[mid])
    az=unit(np.cross(up,view))
    vel=field('TxVel',3)
    if az@vel[mid]<0:
        az*=-1
    rg=unit(view-(view@up)*up)
    df=float(field('SCSS',1)[0,0])
    f0=float(field('SC0',1)[0,0])
    K=src['bins']
    return dict(ref=ref,tx=tx,rx=rx,time=field('TxTime',1).ravel(),vel=vel,
                up=up,az=az,rg=rg,fc=f0+K//2*df,freq=np.array([f0,f0+K//2*df,f0+(K-1)*df]),
                pvp_sha256=sha256(raw).hexdigest())


def reference_grid(g, image, plan):
    ellipsoid,inv_f=6378137.,298.257223563
    e2=1-(1-1/inv_f)**2
    X,Y,Z=g['ref']
    R=math.hypot(X,Y)
    lam=math.atan2(Y,X)
    phi=math.atan2(Z,R*(1-e2))
    for _ in range(12):
        v=ellipsoid/math.sqrt(1-e2*math.sin(phi)**2)
        phi=math.atan2(Z+e2*v*math.sin(phi),R)
    altitude=R/math.cos(phi)-ellipsoid/math.sqrt(1-e2*math.sin(phi)**2)
    east=np.array([-math.sin(lam),math.cos(lam),0.])
    north=np.cross(np.array([math.cos(phi)*math.cos(lam),math.cos(phi)*math.sin(lam),math.sin(phi)]),east)
    lat,lon,side,H=plan['lat_lon_side_height']
    lat,lon=np.deg2rad([lat,lon])
    v=ellipsoid/math.sqrt(1-e2*math.sin(lat)**2)
    origin=np.array([(v+altitude)*math.cos(lat)*math.cos(lon),(v+altitude)*math.cos(lat)*math.sin(lon),
                     (v*(1-e2)+altitude)*math.sin(lat)])-g['ref']
    dy=image['spacing_m'][0]
    xy=np.linspace(-side/2,side/2,round(side/(4*dy))+1)
    e,n=np.meshgrid(xy,xy)
    top=H*(1-2*np.maximum(abs(e),abs(n))/side)
    pos=origin+e.ravel()[:,None]*east+n.ravel()[:,None]*north+top.ravel()[:,None]*g['up']
    endpoints=[]
    for j in (0,-1):
        v=unit(g['tx'][j]-pos)+unit(g['rx'][j]-pos)
        endpoints.append(-g['fc']/C*np.sum(v*g['az'],axis=1))
    step=1/(image['native_rows']*dy)
    lower=math.ceil(np.min(endpoints,axis=0).max()/step)
    upper=math.floor(np.max(endpoints,axis=0).min()/step)
    width=upper-lower+1
    mask=round(1241*width/3655)|1
    sep=max(2,2*round(31*width/3655))
    stride=max(1,round(8*width/3655))
    count=(width-mask-sep)//stride+1
    first=lower+(width-((count-1)*stride+sep+mask))//2+(mask-1+sep)//2
    ky=step*(first+stride*np.arange(count))
    return xy,pos,ky


def motion_angles(g,site,bins,depth):
    sample=np.unique(np.r_[np.arange(0,len(g['time']),8),len(g['time'])-1])
    rays=unit(g['tx'][sample]-site)+unit(g['rx'][sample]-site)
    ky=-g['fc']/C*np.sum(rays*g['az'],axis=1)
    order=np.argsort(ky)
    u=np.interp(np.r_[0.,bins],ky[order],sample[order])
    i=np.minimum(np.floor(u).astype(int),len(g['time'])-2)
    p=(u-i)[:,None]

    def value(a):
        return a[i]+(a[i+1]-a[i])*p

    midpoint=value((g['tx']+g['rx'])/2)
    v=value(g['vel'])[0]
    times=value(g['time'][:,None])[1:,0]
    origin_ray=unit(site-midpoint[0])
    along=unit(v-(v@origin_ray)*origin_ray)
    baseline=(midpoint[1:]-midpoint[0])@along
    speed=np.diff(baseline)/np.diff(times)
    look=midpoint[1:]-site
    ground=look-(look@g['up'])[:,None]*g['up']
    rate=(4*math.pi)*np.r_[speed[:1],speed]*times/np.linalg.norm(ground,axis=1)
    index=min(2.4,depth)/0.036858797794585174+max(0,depth-2.4)/0.08074816571554078
    order=np.argsort(times)
    color=rate[order]*index
    times=times[order]
    j=np.clip(np.searchsorted(times,g['time'])-1,0,len(times)-2)
    return color[j]+(color[j+1]-color[j])*(g['time']-times[j])/(times[j+1]-times[j])


def position(image,g,pixel):
    row,col=pixel
    cy,cx=np.asarray(image['center'],dtype=np.float32)
    dy,dx=np.asarray(image['spacing_m'],dtype=np.float32)
    x=cx+dx*np.float32(col-image['shape'][1]//2)
    y=cy+dy*np.float32(row-image['native_rows']//2)
    return float(x)*g['rg']+float(y)*g['az']


def path(angles,xy,sensor,rho):
    where=rho*(np.cos(angles)[...,None]*xy[0]+np.sin(angles)[...,None]*xy[1])
    total=0
    for view in sensor:
        R=np.linalg.norm(view,axis=-1)
        q=np.sum(where**2,axis=-1)-2*np.sum(view*where,axis=-1)
        total+=q/(np.sqrt(R*R+q)+R)
    return total


def check_scene(xy,sensor,theta,freq,rho,N):
    nodes=np.arange(N)*2*math.pi/N
    reduced=np.arctan2(np.sin(theta),np.cos(theta))
    off=(reduced[:,None]-nodes+math.pi)%(2*math.pi)-math.pi
    w=np.sinc(N*off/(2*math.pi))/np.sinc(off/(2*math.pi))
    vals=np.exp(-1j*2*math.pi*path(nodes,xy,sensor,rho)[...,None]*freq/C)
    moving=np.exp(-1j*2*math.pi*path(theta[:,None],xy,sensor,rho)*freq/C)
    tr=np.einsum('ij,ijk->ik',w,vals)
    ix=np.mod(reduced,2*math.pi)*(N/(2*math.pi))
    j=np.floor(ix).astype(int)
    q=(ix-j)[:,None]
    linear=(1-q)*vals[np.arange(len(theta)),j%N]+q*vals[np.arange(len(theta)),(j+1)%N]
    floor=(vals/3.).sum(axis=1)
    positive=np.einsum('ij,ijk->ik',w+1/3.,vals)
    return dict(N=N,signed_error=float(max(abs(tr-moving).ravel())),
                positive_linear_error=float(max(abs(linear-moving).ravel())),
                positive_common_floor_error=float(max(abs(positive-(moving+floor)).ravel())),
                positive_floor_min_gain=float(np.min(w+1/3.)),
                sum_error=float(max(abs(w.sum(axis=1)-1))),
                square_sum_error=float(max(abs(np.sum(w*w,axis=1)-1))))


def exact_check(xy,sensor,theta,freq,rho_mm,N):
    with mp.workdps(80):
        p,q=[mp.matrix(row.tolist()) for row in xy]
        p=p/mp.norm(p)
        q=q-p*mp.fdot(p,q)
        q=q/mp.norm(q)
        view=[mp.matrix(row.tolist()) for row in sensor]
        rho=mp.mpf(rho_mm)/1000
        t=mp.mpf(float(theta))
        k=2*mp.pi*mp.mpf(float(freq))/C

        def echo(angle):
            coord=rho*(mp.cos(angle)*p+mp.sin(angle)*q)
            value=0
            for r in view:
                R=mp.norm(r)
                change=rho*rho-2*mp.fdot(r,coord)
                value+=change/(mp.sqrt(R*R+change)+R)
            return mp.exp(-mp.j*k*value)

        grid=[2*mp.pi*j/N for j in range(N)]
        m=(N-1)//2
        modes=range(-m,m+1)
        assert len(modes)==N
        w=[mp.fsum(mp.cos(j*(t-a)) for j in modes)/N for a in grid]
        waves=list(map(echo,grid))
        e=echo(t)
        signed=mp.fsum(v*z for v,z in zip(w,waves))-e
        floor_comp=mp.fsum((v+1/mp.mpf(3))*z for v,z in zip(w,waves))-(e+mp.fsum(waves)/3)
        assert abs(signed-floor_comp)<mp.mpf('1e-75')
        return float(abs(signed))


def check_work(work, cfg, bounds):
    split=json.loads((work/'independent_split.json').read_text())
    plan=json.loads(cfg.read_text())
    known={r[0]:r[1:] for r in plan['known']}
    sources={}
    out=[]
    for block in dict.fromkeys(r['block'] for r in split['rows']):
        im=json.loads((work/(block+'.json')).read_text())
        url=im['source']
        if url not in sources:
            sources[url]=source(url)
        g=load_geometry(sources[url],im)
        xy,pts,ky=reference_grid(g,im,plan)
        samples=np.rint(np.linspace(0,im['count']-1,33)).astype(int)
        assert len(set(samples))==33 and g['freq'][-1]<CAP
        for site in (r for r in split['rows'] if r['block']==block):
            name=site['id']
            e,n,z=known[name]
            i,j=(np.argmin(abs(xy-a)) for a in [e,n])
            where=pts[j*len(xy)+i]
            angles=motion_angles(g,where,ky,site['nominal_depth_m'])
            cen=position(im,g,site['rc'])
            view=[g[key]-cen for key in ('tx','rx')]
            closest=min(float(np.linalg.norm(x,axis=1).min()) for x in view)
            assert closest>float(RMIN)
            basis=np.array([g['rg'],g['az']])
            np.testing.assert_allclose(basis@basis.T,np.eye(2),atol=2e-15)
            with np.load(work/f'{block}_point_{name}.npz',allow_pickle=False) as f:
                saved=f['delay']
            rays=[v[samples,None,:] for v in view]
            for k,rho in enumerate(RADII,1):
                exact_path=path(angles[samples,None],basis,rays,rho/1000).ravel()
                error=float(max(abs(exact_path-(saved[k,samples]-saved[0,samples]))))
                assert error<5e-8,(block,name,rho,error)
                row_data=[]
                for N,bound in zip(SIZES,bounds[str(rho)]):
                    row=check_scene(basis,rays,angles[samples],g['freq'],rho/1000,N)
                    hp=exact_check(basis,[v[8192] for v in view],angles[8192],g['freq'][-1],rho,N)
                    assert hp<=float(bound['signed_bound_upper'])
                    assert row['signed_error']<=float(bound['signed_bound_upper'])+3e-13, (row,bound)
                    assert row['positive_linear_error']<=float(bound['positive_linear_bound_upper'])+3e-13
                    assert row['positive_floor_min_gain']>=-1e-14 if N>=9 else True
                    row_data.append(dict(**row,high_precision_error=hp))
                out.append(dict(block=block,site=name,radius_mm=rho,closest_range_m=closest,
                                path_check_m=error,pulses=samples.tolist(),freq_hz=g['freq'].tolist(),
                                public_source=url,pvp_sha256=g['pvp_sha256'],checks=row_data))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path)
    p.add_argument('--plan',type=Path)
    args=p.parse_args()
    b={str(r):[rigorous_bound(r,n) for n in SIZES] for r in RADII}
    sources=check_work(args.work,args.plan,b) if args.work else []
    print(json.dumps(dict(plan=PLAN,bounds=b,cases=sources),indent=2,allow_nan=False))
