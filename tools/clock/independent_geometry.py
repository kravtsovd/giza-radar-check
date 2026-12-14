"""Can the Piramidi v1.9 port distinguish 648 m and 1200 m from shallower sinusoids?

Input: public CPHD position and pulse records downloaded by fetch.py. No signal samples.
Independent calculation using the defaults at the pinned source. No third-party code imported.
"""
from pathlib import Path
import argparse
from xml.etree import ElementTree as ET
import json
import numpy as np
from timing import vectors

PIN='4167c9c5a557470424ee003d0634979fcd8daec8'
SOURCE='https://github.com/gabriele-marc69/Piramidi/blob/'+PIN+'/capella/'
PYRAMIDS={'khufu': (29.979167,31.134167,230.3,138.5),
          'khafre': (29.976128,31.130589,215.3,136.4),
          'menkaure': (29.972402,31.128073,102.2,61.)}
DAY={'20240916':'capella-cphd-sep','20241004':'capella-cphd-oct'}
L0=.036858797794585174
L1=.08074816571554078
Z0=2.4
C=299792458.
A=6378137.
E2=1-(1-1/298.257223563)**2
FIRST=100000
COUNT=16384


def path_index(z):
    return np.minimum(z,Z0)/L0+np.maximum(z-Z0,0)/L1


def depth(index):
    return index*L0 if index<=Z0/L0 else (index-Z0/L0)*L1+Z0


def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def earth(ll,h):
    lat,lon=np.deg2rad(ll)
    r=A/np.sqrt(1-E2*np.sin(lat)**2)
    return np.array([(r+h)*np.cos(lat)*np.cos(lon),(r+h)*np.cos(lat)*np.sin(lon),
                     (r*(1-E2)+h)*np.sin(lat)])


def fields(folder,day,first=FIRST,count=COUNT):
    key=DAY[day]
    item,good,*_=vectors(key,folder)
    ix=np.arange(first,first+count)
    xml=ET.parse(folder/key/'source.xml').getroot()
    for el in xml.iter():el.tag=el.tag.split('}')[-1]
    assert int(xml.findtext('Global/SGN'))==1
    ns=int(xml.findtext('Data/Channel/NumSamples'))
    hdr=np.memmap(folder/key/'pvp.bin',mode='r',dtype='>f8').reshape(-1,item['layout']['stride']//8)
    def col(name,w=1):
        x=xml.find('PVP/'+name)
        start=int(x.findtext('Offset'))
        assert int(x.findtext('Size'))==w
        return hdr[first:first+count,start:start+w].astype(float).squeeze()
    tx,rx,v,rp=[col(v,3) for v in ('TxPos','RcvPos','TxVel','SRPPos')]
    f=col('SC0')+ns*.5*col('SCSS')
    assert not np.ptp(f) and not np.ptp(col('SCSS'))
    srp=rp.mean(axis=0)
    up=unit(srp/np.array([1.,1.,1-E2]))
    los=unit(srp-tx[count//2])
    inc=float(np.arccos(-los@up))
    az=unit(np.cross(up,los))
    if az@v[count//2]<0:az=-az
    rays=unit(tx[[0,-1]]-srp)
    da=C/f[0]/(2*np.arccos(rays[0]@rays[1]))
    dr=C/(2*ns*col('SCSS')[0]*np.sin(inc))
    # port uses the pulse block as indexed, not just valid rows.
    return dict(t=col('TxTime'),p=tx-srp,q=rx-srp,v=v,fc=f[0],az=az,up=up,inc=inc,ref=srp,da=da,dr=dr,
                good=int(np.isin(ix,good).sum()),first=int(first),count=int(count),srp_span_m=np.ptp(rp,axis=0).tolist(),
                url=item['url'],hash=item['parts']['pvp.bin']['sha256'])


def site(g,name):
    x,y,z=g['ref']
    lon=np.arctan2(y,x)
    lat=np.arctan2(z,np.hypot(x,y)*(1-E2))
    for _ in range(10):
        rad=A/np.sqrt(1-E2*np.sin(lat)**2)
        lat=np.arctan2(z+E2*rad*np.sin(lat),np.hypot(x,y))
    h=np.hypot(x,y)/np.cos(lat)-A/np.sqrt(1-E2*np.sin(lat)**2)
    east=np.array([-np.sin(lon),np.cos(lon),0])
    north=np.cross([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],east)
    latp,lonp,side,height=PYRAMIDS[name]
    center=earth([latp,lonp],h)-g['ref']
    n=round(side/g['da'])+1
    coord=np.linspace(-side/2,side/2,n)
    en=np.stack(np.meshgrid(coord,coord),axis=-1).reshape(-1,2)
    top=height*(1-2*np.max(np.abs(en),axis=1)/side)
    pos=center+en[:,:1]*east+en[:,1:]*north+top[:,None]*g['up']
    rows=int(4*(2**.5*(side+40)+40)/g['da'])|1
    return dict(center=center,en=en,pos=pos,top=top,step=side/(n-1),n=n,rows=rows,east=east,north=north)


def sky(g,pts):
    def at(j):return -g['fc']/C*np.sum((unit(g['p'][j]-pts)+unit(g['q'][j]-pts))*g['az'],axis=-1)
    return at(0),at(-1)


def bank(g,s):
    h,k=sky(g,s['pos'])
    inc=4/(s['rows']*g['da'])
    low=int(np.ceil(np.minimum(h,k).max()/inc))
    high=int(np.floor(np.maximum(h,k).min()/inc))
    S=high-low+1
    mask=round(1241*S/3655)|1
    shift=max(2,2*round(31*S/3655))
    step=max(1,round(8*S/3655))
    K=(S-mask-shift)//step+1
    occ=(K-1)*step+shift+mask
    m0=low+(S-occ)//2+(mask-1+shift)//2
    return dict(K=K,W=round(175*K/295),mask=mask,sep=shift,step=step,low=low,high=high,
                first_center=m0,delta=inc,centers=(m0+np.arange(K)*step)*inc)


def geometry(g,point,b):
    idx=np.unique(np.r_[np.arange(0,g['count'],8),g['count']-1])
    ky=-g['fc']/C*np.sum((unit(g['p'][idx]-point)+unit(g['q'][idx]-point))*g['az'],axis=-1)
    if ky[-1]<ky[0]:idx=idx[::-1];ky=ky[::-1]
    assert np.all(np.diff(ky)>0)
    sample=np.r_[0.,b['centers']]
    assert ky[0]<=sample.min() and sample.max()<=ky[-1]
    f=np.interp(sample,ky,idx)
    i=np.minimum(f.astype(int),g['count']-2)
    def interpolate(x):
        return x[i]+(x[i+1]-x[i])*(f-i)[:,None]
    time=interpolate(g['t'][:,None])[1:,0]
    pos=interpolate((g['p']+g['q'])/2)
    v=interpolate(g['v'])[0]
    u=unit(point-pos[0])
    B=np.sum((pos[1:]-pos[0])*unit(v-u*(u@v)),axis=-1)
    radial=pos[1:]-point
    r=np.linalg.norm(radial,axis=1)
    sin=np.sqrt(1-((np.sum(radial*g['up'],axis=-1))/r)**2)
    speed=np.diff(B)/np.diff(time)
    slope=4*np.pi*np.r_[speed[0],speed]/(r*sin)
    return dict(time=time,reference=f[0],rate=slope*time,slope=slope,r=r,B=B)

def period(G):
    t=np.arange(len(G),dtype=float)-(len(G)-1)/2
    return abs(2*np.pi*(t@t)/(t@G))


def partner(G,z):
    p=period(G)
    q=round(path_index(z)/p)
    return depth(abs(path_index(z)-q*p))


def span(G,z):
    theta=G*path_index(z)
    return np.stack((np.cos(theta),np.sin(theta)),axis=-1)


def project(G,true_z,other_z,W):
    # compare real two-column spans so negative rotation and free ellipse orientation are both allowed.
    y=span(G,true_z)
    x=span(G,other_z)
    def gram(a,b):
        return np.einsum('...ki,...kj->...ij',a,b)
    def test(a,b):
        qa=np.linalg.qr(a)[0];qb=np.linalg.qr(b)[0]
        overlap=gram(qa,qb)
        return np.linalg.svd(overlap,compute_uv=False)**2
    full=test(x,y)
    j=np.arange(W)[None,:]+np.arange(len(G)-W+1)[:,None]
    yy=y[j];xx=x[j]
    r=test(xx,yy)
    coef=np.linalg.solve(gram(xx,xx),gram(xx,yy))
    s=np.linalg.svd(coef,compute_uv=False)
    ba=s[:,1]/s[:,0]
    pred=np.einsum('nki,nij->nkj',xx,coef)
    loss=np.sum((pred-yy)**2,axis=(1,2))
    variance=np.sum((yy-yy.mean(1,keepdims=True))**2,axis=(1,2))
    adj=1-loss/variance*((2*W-1)/(2*W-5))
    return dict(min_full=float(full.min()),max_full=float(full.max()),min_window=float(r.min()),
                max_window=float(r.max()),circular_min_adjusted=float(adj.min()),
                circular_max_adjusted=float(adj.max()),circular_min_ratio=float(ba.min()),
                n_windows=len(r),min_hand=float(np.min(np.sign(np.linalg.det(coef)))),
                max_hand=float(np.max(np.sign(np.linalg.det(coef)))))


def controls(s):
    cells=s['n']
    draws=np.random.default_rng(0).integers(1-cells,cells,(8000,2))
    step=s['step']
    d=np.linalg.norm(draws,axis=1)*step
    chosen=draws[d>=30][:1000]
    dx=np.abs(chosen)
    short=step*np.linalg.norm(np.minimum(dx,cells-dx),axis=1)
    physical=step*np.linalg.norm((cells//2+chosen)%cells-cells//2,axis=1)
    return dict(n=len(short),unique=len(np.unique(chosen%cells,axis=0)),wrapped_under_30=int(sum(short<30)),
                center_under_30=int(sum(physical<30)),min_center_m=float(min(physical)),
                under_10=int(sum(physical<10)),cs_m=step)


def samples(g,s,b,name):
    ix=np.unique(np.linspace(0,s['n']-1,5).round().astype(int))
    ix=(ix[:,None]*s['n']+ix).ravel()
    G=np.array([geometry(g,s['pos'][i],b)['rate'] for i in ix])
    assert np.all(np.isfinite(G))
    return dict(n=s['n'],rows=s['rows'],K=b['K'],W=b['W'],mask=b['mask'],sep=b['sep'],
                step=b['step'],ky_ends=b['centers'][[0,-1]].tolist(),point_ids=ix.tolist(),
                range_az_m=[g['dr'],g['da']/4],angular_span_rad=float(np.median(np.ptp(G,axis=1))),
                limit_m_25_points=depth(np.pi/abs(np.diff(G)).max()),controls=controls(s))


def fold_summary(g,s,b,j):
    G=geometry(g,s['pos'][j],b)
    h=float(s['top'][j])
    res=dict(grid_index=int(j),height_m=h,en=s['en'][j].tolist(),cases=[])
    for label,t0 in [('file',0.),('start_of_selected_block',g['t'][0]),('midpoint',G['time'].mean())]:
        r=G['rate']-t0*G['slope']
        values=[]
        for d in [648.,1200.]:
            z=h+d
            alt=partner(r,z)
            values.append(dict(below_base_m=d,primary_m=z,partner_m=alt,partner_below_base_m=alt-h,
                               agreement=project(r,z,alt,b['W'])))
        res['cases'].append(dict(reference=label,time_shift_s=t0,period_lower_layer_m=L1*period(r),values=values))
    return res


def point(g,s,h,de,dn,name='khafre'):
    side,H=PYRAMIDS[name][-2:]
    return s['center']+(1-h/H)*side/2*(s['east']*de+s['north']*dn)+h*g['up']


def concurrent(gs,ss,bs,de,dn):
    # The fitted period sets a candidate. Direct projection then uses each unmodified nonuniform G.
    def aliases(h):
        out=[]
        for g,s,b in zip(gs,ss,bs):
            G=geometry(g,point(g,s,h,de,dn),b)['rate']
            out.append((partner(G,648+h)-h,G))
        return out
    lo=0.;hi=60.
    for _ in range(45):
        h=.5*(hi+lo)
        a,b=aliases(h)
        if a[0]>b[0]:lo=h
        else:hi=h
    assert abs(a[0]-b[0])<1e-6
    d=.5*(a[0]+b[0])
    rad=(1-h/PYRAMIDS['khafre'][3])*PYRAMIDS['khafre'][2]/2
    return dict(en_m=[rad*de,rad*dn],surface_height_m=h,shallow_below_base_m=d,deep_below_base_m=648.,
                projections={day:project(u[1],648+h,d+h,v['W']) for day,u,v in zip(DAY,[a,b],bs)})


def nearest_grid(gs,ss,bs,candidate):
    out={}
    for g,s,b,day in zip(gs,ss,bs,DAY):
        n=s['n']
        v=int(np.argmin(np.linalg.norm(s['en']-candidate['en_m'],axis=1)))
        iN,iE=divmod(v,n)
        jj=np.arange(-4,5)+v
        assert iE>=4 and iE+4<n
        h=float(s['top'][v])
        assert np.ptp(s['top'][jj])<1e-10
        shallow=h+candidate['shallow_below_base_m']
        rows=[]
        for delta in [.5,.05]:
            x=.1+delta*round((shallow-.1)/delta)
            ps=[project(geometry(g,s['pos'][j],b)['rate'],648.+h,x,b['W']) for j in jj]
            rows.append(dict(step_m=delta,partner_on_grid_m=x,partner_below_base_m=x-h,
                             min_full=min(p['min_full'] for p in ps),min_window=min(p['min_window'] for p in ps),
                             minimum_ratio=min(p['circular_min_ratio'] for p in ps),
                             worst_best_score=min(p['circular_max_adjusted'] for p in ps),
                             worst_any_score=min(p['circular_min_adjusted'] for p in ps),
                             positive=sum(p['circular_max_adjusted']>0 and p['circular_min_ratio']>.1 for p in ps)))
        out[day]=dict(row=iN,center=iE,cols=[int(j%n) for j in jj],en_m=s['en'][v].tolist(),
                      height_m=h,common_surface_partner_m=shallow,scores=rows)
    return out


def report(folder):
    gs=[];ss=[];bs=[]
    data=dict(source=SOURCE+'cappela_mio.py',readme=SOURCE+'README.md',
              sections=['499-532','635-668','1553-1556','2512-2569','2649-2699','2702-2746','2749-2817','2924-2969','2997-3029','4110-4114'],
              selected_range_half_open=[FIRST,FIRST+COUNT],upper_m=L0,lower_m=L1,layer_boundary_m=Z0,
              warnings=['Alternative implementation. No author acquisition, signal, or observed depth used.',
                        'Limits use a 5 by 5 stencil. The port scans every surface point.',
                        'Circular adjusted scores are analytic motion probes with the port equations.',
                        'Continuous depth partners are candidates from a linear slope. Comparisons keep the real curvature.',
                        'Wrapped control distances apply to the origin at the center. They do not count hits.'],
              scenes={})
    for day in DAY:
        g=fields(folder,day)
        d=data['scenes'][day]=dict(source=g['url'],pvp=g['hash'],valid=g['good'],range_m=g['dr'],az_m=g['da'],
                         tx_s=g['t'][[0,-1]].tolist(),sites={})
        for name in PYRAMIDS:
            s=site(g,name)
            b=bank(g,s)
            d['sites'][name]=samples(g,s,b,name)
            if name=='khafre':
                center=len(s['top'])//2
                d['khafre']=[fold_summary(g,s,b,j) for j in [0,center,s['n']-1]]
                gs.append(g);ss.append(s);bs.append(b)
    c=data['concurrent']=[concurrent(gs,ss,bs,de,dn) for de,dn in [(0,1),(1,0),(0,-1),(-1,0)]]
    data['north_nine_columns']=nearest_grid(gs,ss,bs,c[0])
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(report(a.cache),indent=2,allow_nan=False)+'\n')

