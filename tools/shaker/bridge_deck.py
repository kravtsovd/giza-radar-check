"""Registration by static texture and independent footway endpoints, before estimating movement.
https://github.com/kravtsovd/giza-radar-check/issues/20
OSM https://www.openstreetmap.org/way/4548444 (OpenStreetMap contributors, ODbL).
"""
from bridge_crossing import Path,np,dump,sha,read,argparse,INDEX,entry,load_raw
from scipy.ndimage import map_coordinates
from scipy.special import expit
from scipy.optimize import minimize

FOOT=np.array([[55.8544760,-4.2559257],[55.8555617,-4.2550706]])
STATIONS=np.array([20.4,42.1,64.,85.9,107.6])
RELATIVE_H=-4.


def ecef(lat,lon,h):
    p,l=np.deg2rad([lat,lon])
    e2=6.6943799901413165e-3
    r=6378137./np.sqrt(1.-e2*np.sin(p)**2)
    return np.array([(r+h)*np.cos(p)*np.cos(l),(r+h)*np.cos(p)*np.sin(l),(r*(1.-e2)+h)*np.sin(p)])


def projection(cfg):
    # use a physical deck frame in meters and retain the signs of the actual SICD basis.
    g=cfg['geometry']
    z=cfg['metadata']
    center=np.array(g['ecf'])
    h=g['center'][2]+RELATIVE_H
    ends=np.stack([ecef(*pos,h) for pos in FOOT])
    origin=ends.mean(axis=0)
    delta=ends[1]-ends[0]
    axis=delta/np.linalg.norm(delta)
    up=ecef(*g['center'][:2],h+1)-ecef(*g['center'][:2],h)
    east=np.cross(axis,up)
    unit=np.stack([axis,east,up])
    assert np.max(abs(unit@unit.T-np.eye(3)))<1.e-4
    basis=np.array([g['row'],g['col']])
    proj=basis/np.array([z['Grid/Row/SS'],z['Grid/Col/SS']])[:,None]
    mat=proj@unit.T
    base=np.array(g['reference'])+proj@(origin-center)
    return dict(base=base,matrix=mat,span=float(np.linalg.norm(delta)),axis=unit,origin=origin,
                projected_gap=float(4.5*(mat[1,1]-mat[0,1]*mat[1,0]/mat[0,0])))


def grid(project,x,y,offset=(0,0),slope=0.,rotate=0.):
    xx,yy=np.broadcast_arrays(np.asarray(x)-64,np.asarray(y))
    xy=np.stack([xx+offset[0],yy+offset[1]+slope*xx,xx*rotate])
    h=np.asarray(project['base'])
    return np.einsum('ij,j...->...i',np.asarray(project['matrix']),xy)+h


def log_power(z,y0):
    m,n=z.shape
    x0=n//2-1200
    a=np.asarray(z[:,x0:x0+2400],np.complex128)
    b=20*np.log10(np.maximum(abs(a),1.e-8))
    return b,[y0,x0]


def sample(image,zero,pts,order=1):
    p=pts-zero
    assert p[...,0].min()>=1 and p[...,0].max()<len(image)-1
    assert p[...,1].min()>=1 and p[...,1].max()<image.shape[1]-1
    return map_coordinates(image,np.moveaxis(p,-1,0),order=order)


def inspect(d):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(len(INDEX),2,figsize=(13,1.55*len(INDEX)),gridspec_kw={'width_ratios':[5,1.3]})
    x=np.arange(-6.,134.,.125)
    y=np.arange(-15.,15.05,.125)
    for i,key in enumerate(INDEX):
        cfg,z,y0=load_raw(d,key)
        az=projection(cfg)
        a,b=log_power(z,y0)
        p=grid(az,x[None,:],y[:,None])
        prof=sample(a,b,p)
        ax,strip=axes[i]
        lo,hi=np.percentile(prof,[7,99.7])
        ax.imshow(prof,aspect='auto',origin='lower',extent=[x[0],x[-1],y[0],y[-1]],vmin=lo,vmax=hi,cmap='gray')
        ax.set_ylabel(key,rotation=0,ha='right')
        for u in STATIONS:ax.axvline(u,color='#ffad12',lw=.45,alpha=.6)
        strip.plot(np.median(prof[:,(x>10)&(x<118)],axis=1),y,lw=1)
        strip.set_ylim([-15.,15.])
        for val in (-2.25,2.25):
            ax.axhline(val,color='#14ddcc',lw=.45)
            strip.axhline(val,color='#14aa99',lw=.45)
        print(key,'center',az['base'].round(2),'step',az['matrix'][:,0].round(2),'gap',round(az['projected_gap'],2))
    fig.tight_layout(pad=.3)
    fig.savefig(d/'footway.png',dpi=115)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    q=p.parse_args()
    inspect(q.folder)

