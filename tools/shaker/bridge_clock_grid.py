"""Two prespecified paired comparisons, ground time and horizontal viewing azimuth.
https://github.com/kravtsovd/giza-radar-check/issues/20
The timing contrast is geometric. Neither alignment uses observed phase histories.
"""
from bridge_crossing import Path,np,dump,sha,read,argparse,INDEX,entry,ET
from bridge_register import PAIRS,SINGLES
from datetime import datetime

WIDTH=.30
STEP=.10
HERTZ=1.771


def model(d,key):
    folder,r=entry(d,key)
    root=ET.parse(folder/'sicd.xml')
    for q in root.iter():q.tag=q.tag.split('}')[-1]
    g=r['geometry']
    meta=r['metadata']
    epoch=datetime.fromisoformat(meta['time_start'].replace('Z','+00:00'))
    p,l=np.deg2rad(g['center'][:2])
    east=np.array([-np.sin(l),np.cos(l),0])
    up=np.array([np.cos(l)*np.cos(p),np.sin(l)*np.cos(p),np.sin(p)])
    north=np.cross(up,east)
    coef=[]
    for c in 'XYZ':
        poly=root.find('Position/ARPPoly/'+c)
        coef.append([float(a.text) for a in sorted(poly,key=lambda a:int(a.attrib['exponent1']))])
    def orbit(t):
        return np.polynomial.polynomial.polyval(t,np.array(coef).T).T
    def look(t):
        a=orbit(t)-g['ecf']
        return a/np.linalg.norm(a,axis=-1,keepdims=True)
    def azimuth(t):
        u=look(t)
        return np.arctan2(np.sum(u*east,axis=-1),np.sum(u*north,axis=-1))
    tc=float(root.findtext('SCPCOA/SCPTime'))
    assert abs((np.rad2deg(azimuth(tc))-g['azimuth']+180)%360-180)<.001
    # use the common support at maximum radial wavenumber, not the full collection duration.
    t=np.linspace(0,meta['Timeline/CollectDuration'],100001)
    theta=np.polynomial.polynomial.polyval(t,meta['pfa'])
    assert np.all(np.diff(theta)>0) or np.all(np.diff(theta)<0)
    if theta[0]>theta[-1]:t,theta=t[::-1],theta[::-1]
    ang=np.arctan2([meta['PFA/Kaz1'],meta['PFA/Kaz2']],meta['PFA/Krg2'])
    assert ang[0]>theta[0] and ang[1]<theta[-1]
    lo,hi=np.sort(np.interp(ang,theta,t))
    lo=max(meta['ImageFormation/TStartProc'],lo)
    hi=min(meta['ImageFormation/TEndProc'],hi)
    return dict(time=epoch,lo=lo,hi=hi,look=look,az=azimuth)


def overlap(d,code):
    a,b=[model(d,code+sat) for sat in ['U07','U08']]
    dt=(b['time']-a['time']).total_seconds()
    assert dt==1.
    g=np.arange(0.,max(a['hi'],b['hi']+dt),STEP)
    ok=(g>a['lo']+WIDTH/2)&(g<a['hi']-WIDTH/2)&(g-dt>b['lo']+WIDTH/2)&(g-dt<b['hi']-WIDTH/2)
    x=g[ok]
    t=np.linspace(b['lo']+WIDTH/2,b['hi']-WIDTH/2,60001)
    u=b['az'](t)
    if u[0]>u[-1]:u,t=u[::-1],t[::-1]
    assert np.all(np.diff(u)>0)
    alpha=a['az'](x)
    use=(alpha>u[0])&(alpha<u[-1])
    x=x[use]
    w=np.interp(alpha[use],u,t)
    same=x-dt
    assert max(abs(a['az'](x)-b['az'](w)))<1.e-8 and abs(np.diff(x)-STEP).max()<1.e-9
    def diff(v):
        return np.rad2deg(np.arccos(np.clip(np.sum(a['look'](x)*b['look'](v),axis=-1),-1.,1.)))
    delta=w+dt-x
    shift=(360*HERTZ*delta+180)%360-180
    print(code,len(x),x[0],x[-1],np.round([delta.min(),delta.max(),np.mean(shift)],6))
    return dict(reference=x,utc=same,view=w,epoch_s=dt,view_lag_s=delta,phase_deg=shift,
                angle_at_utc_deg=diff(same),angle_at_view_deg=diff(w))


def run(d):
    clocks={k:overlap(d,k) for k in PAIRS}
    for key in SINGLES:
        a=model(d,key)
        g=np.arange(0.,a['hi'],STEP)
        t=g[(g>a['lo']+WIDTH/2)&(g<a['hi']-WIDTH/2)]
        clocks[key]=dict(reference=t)
    dump(d/'bridge_clock_grid.json',dict(width=WIDTH,step=STEP,frequency=HERTZ,clocks=clocks))
    print('grid',sha((d/'bridge_clock_grid.json').read_bytes()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    g=p.parse_args()
    run(g.folder)

