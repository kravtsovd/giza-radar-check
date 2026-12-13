"""Locate the bridge pixels without using their motion. Pixels are in range, azimuth order.
Paper https://strathprints.strath.ac.uk/92689/1/Lotti-etal-EVACES-2025-Vibration-based-Structural-Health-Monitoring.pdf#page=7 Fig. 5
Journal https://doi.org/10.1155/stc/3858095 Figs. 14, 16 and 17
PDF copies are not bundled. Supply evaces-bridge.pdf and wiley-bridge.pdf to --sources.
The optical plots mark neighborhoods. They do not identify exact radar array indices.
Registration https://github.com/kravtsovd/giza-radar-check/issues/18
"""
from fetch import np,Path,sha,read,dump
from scipy import ndimage as ndi,signal, optimize
from PIL import Image
from io import BytesIO
import fitz
import argparse

FIGURE='fdaa1e2d7b1b23f80f6498c593468e41453297863d415ec13384f4e72a869297'
BRIDGE='28b2bf56959671b9c9646872ff76dde0d4a7fb10962e611e11da75cb9df995c8'
HEADER='3ceab966c9264f27cd04d0c44f964b2cff9057459064a9a440b110508cc4c7af'
PX=np.array([[42.3,193.5],[37.6,191.0],[155.9,285.5],[90.6,228.1]])

def portrait(f):
    t=np.mean(f,axis=2)
    y,x=np.indices(t.shape)
    visible=(y>=3)&(y<=179)&(x>=47)&(x<=418)
    for cy,cx in PX:visible&=(abs(y-cy)>16)|(x<cx-12)|(x>cx+25)
    tiles=(y//14+x//14)%2
    usable=visible&(y%14>1)&(y%14<12)&(x%14>1)&(x%14<12)
    return t[0:183,44:422],[(usable&(tiles==v))[0:183,44:422] for v in (0,1)]

def norm_corr(a,t,m):
    # template mean and search mean must use the very same mask.
    q=m.astype(np.float32)
    u=(t-t[m].mean())*q
    u=(u/np.sqrt((u*u).sum())).astype(np.float32)
    conv=lambda x,y:signal.fftconvolve(x,y[::-1,::-1],mode='valid')
    dot=conv(a,u)
    den=conv(a*a,q)-conv(a,q)**2/q.sum()
    return dot/np.sqrt(np.maximum(1.e-9,den))

def first(a,t,m,shape=(600,800)):
    initial=[]
    ry,rx=np.array(shape)/t.shape
    img=ndi.gaussian_filter(a,[.45*ry,.45*rx])
    search=ndi.zoom(img,[1/ry,1/rx],grid_mode=True,mode='nearest',order=1)
    for row,col in ((1,1),(-1,1),(1,-1),(-1,-1)):
        r=norm_corr(search,np.ascontiguousarray(t[::row,::col]),m[::row,::col])
        u,v=np.unravel_index(r.argmax(),r.shape)
        d,c=np.array(a.shape)/search.shape
        scale=np.array([ry*row,rx*col])
        coord=np.array([u*d+(ry-1)*.5+(row<0)*(shape[0]-ry),
                   v*c+(rx-1)*.5+(col<0)*(shape[1]-rx)])
        keep=r[u,v]
        y,x=np.indices(r.shape)
        r[(ry*(y-u))**2+(rx*(x-v))**2<=144]=-np.inf
        u2,v2=np.unravel_index(r.argmax(),r.shape)
        initial.append([float(keep),float(r[u2,v2]),coord.tolist(),scale.tolist(),[(u2-u)*ry,(v2-v)*rx]])
    return sorted(initial,reverse=True)

def project(origin,steps,points):
    return origin+np.array(steps)*np.asarray(points)

def refine(a,t,m,guess,bound=4):
    # Profile the translation and two pixel spacings, preserving the orientation from the independent coarse search.
    rows,cols=np.where(m)
    center=np.array(t.shape)/2-.5
    data=t[m]
    unit=(data-data.mean())/np.linalg.norm(data-data.mean())
    uv=np.array([rows-center[0],cols-center[1]])/center[:,None]
    x0=np.r_[np.array(guess[2])+center*guess[3],center*guess[3]]
    def merit(x):
        q=ndi.map_coordinates(a,x[:2,None]+x[2:,None]*uv,order=1,mode='nearest').astype(float)
        q-=q.mean()
        return -(q*unit).sum()/max(1.e-15,np.linalg.norm(q))
    res=optimize.minimize(merit,x0,method='Powell',bounds=np.c_[x0-bound,x0+bound],options={'ftol':1.e-9,'xtol':.0001})
    return float(-res.fun),res.x[:2]-res.x[2:],res.x[2:]/center

def correlation(a,t,m,origin,steps):
    y,x=np.where(m)
    coord=np.array(origin)[:,None]+np.array(steps)[:,None]*np.array([y,x])
    q=ndi.map_coordinates(a,coord,order=1,mode='nearest')
    return float(np.corrcoef(q,t[m])[0,1])


WILEY='cb13ef4a63a332d11472a5be35519e29c73aefbe0dd396859c176f451972401e'
# Order of the nine visible disks in Figure 17a, north to south on the page.
DISKS=np.array([[104,70.5],[124,76],[189.6,105.4],[261.6,146],[301,163],[315,174],[439,227],[460,239],[484.7,250.5]])
TRIANGLES=np.array([[177,141],[254,193],[331,245],[408,297]])
PANELS=(1196,664,668,672,699,604)


def raster(src,idx):
    with fitz.open(src/('evaces-bridge.pdf' if idx==1196 else 'wiley-bridge.pdf')) as doc:
        f=doc.extract_image(idx)['image']
    if idx==1196:assert sha(f)==FIGURE
    return np.array(Image.open(BytesIO(f)).convert('RGB')).astype(float)


def circle(f,idx):
    if idx not in (664,668,672):return None
    a=(f[:,:,0]-np.max(f[:,:,1:],axis=2))>60
    a[:,0:70]=False
    lab,n=ndi.label(a)
    i=int(np.bincount(lab.ravel())[1:].argmax())+1
    assert 525<np.sum(lab==i)<575
    return np.array(ndi.center_of_mass(a,lab,i))


def journal(f,idx):
    t=f.mean(axis=2)
    y,x=np.indices(t.shape)
    vis=(y>=5)&(y<t.shape[0]-5)&(x>=5)&(x<t.shape[1]-5)
    if idx in (664,668,672):
        cy,cx=circle(f,idx)
        vis&=((y-cy)**2+(x-cx)**2>21**2)
        for cy,cx in TRIANGLES:
            vis&=((y-cy)**2+(x-cx)**2>21**2)
        vis&=(x>88)|(y<382)
    if idx==699:
        for cy,cx in np.vstack([DISKS,TRIANGLES*[568/515,324/402]]):
            vis&=((y-cy)**2+(x-cx)**2>17**2)
        vis&=(x>62)|(y<423)
        vis&=(x<243)|(y>267)
    u=21
    tiles=(y//u+x//u)%2
    usable=vis&(y%u>1)&(y%u<u-2)&(x%u>1)&(x%u<u-2)
    return t,[(usable&(tiles==v)) for v in (0,1)]


def reduced(mask,cap):
    loc=np.argwhere(mask)
    if len(loc)<=cap:return mask
    sample=np.random.default_rng(7511).choice(len(loc),cap,replace=False)
    chosen=np.zeros_like(mask)
    chosen[tuple(loc[sample].T)]=True
    return chosen


def fit_model(amp,t,mask,test,initial,ev):
    # Hold back tile interiors before choosing contrast and blur on the fitting portion.
    small=reduced(mask,17000)
    choices=[]
    variants=[(16,(1.25,.85)),(32,(1.25,.85)),(16,(.85,.55)),(16,(1.6,1.05)),
              (10,(1.25,.85)),(8,(1.6,1.05)),(64,(1.25,.85)),(32,(1.6,1.05))] if ev else [
               (64,.68),(100,.85),(160,.85),(160,1.1),(250,.85),(250,1.1),(400,.65),
               (64,1.3),(128,1.65),(320,1.5),(64,.4)]
    for limit,sigma in variants:
        img=ndi.gaussian_filter(np.minimum(amp,limit),sigma)
        trained,origin,step=refine(img,t,small,initial)
        choices.append((trained,origin,step,limit,sigma))
    top,orig,scale,limit,sigma=max(choices,key=lambda q:q[0])
    img=ndi.gaussian_filter(np.minimum(amp,limit),sigma)
    trained,origin,step=refine(img,t,mask,[None,None,orig,scale],bound=1.8)
    hold=correlation(img,t,test,origin,step)
    # Five fits omit successive strips. This measures shift sensitivity, not independent confidence.
    y,x=np.indices(mask.shape)
    probes=[]
    for n in range(5):
        group=small&((5*y//mask.shape[0])!=n)
        _,o,s=refine(img,t,group,[None,None,origin,step],bound=1.8)
        probes.append([o,s])
    return dict(train=trained,check=hold,origin=origin,steps=step,clip=limit,
                sigma=sigma,jackknife=probes,n_train=int(mask.sum()),n_check=int(test.sum()))


def register(a,f,idx,base):
    ev=idx==1196
    t,(left,right)=portrait(f) if ev else journal(f,idx)
    shape=(600,800 if idx in (604,1196) else 400)
    # Clockwise flips are irrelevant here. Axis captions constrain row and column identity.
    coarse=first(np.minimum(a,25 if ev else 80),t,left,shape)
    s=coarse[0]
    assert min(s[3])>0
    delta=np.maximum(0,np.rint(np.array(s[2])-50).astype(int))
    y,x=delta
    amp=a[y:y+shape[0]+100,x:x+shape[1]+100]
    model=fit_model(amp,t,left,right,[0,0,s[2]-delta,s[3]],ev)
    model['origin']+=delta+base
    model['coarse']=coarse
    model['alternative']=max(coarse[1][0],s[1])
    for m in model['jackknife']:m[0]+=delta+base
    points=PX-[0,44] if ev else DISKS if idx==699 else [] if idx==604 else [circle(f,idx)]
    labels=['E1','E2','E3','E4'] if ev else (
        [f'J{i}' for i in range(1,10)] if idx==699 else [] if idx==604 else [f'W{(idx-660)//4}'])
    model['observations']={}
    for name,p in zip(labels,points,strict=True):
        v=project(model['origin'],model['steps'],p)
        jk=np.array([project(o,s,p) for o,s in model['jackknife']])
        model['observations'][name]=dict(displayed=p,pixel=v,
            max_change=float(np.max(np.linalg.norm(jk-v,axis=1))))
    return model


def run(folder,src):
    assert sha((src/'evaces-bridge.pdf').read_bytes())==HEADER
    assert sha((src/'wiley-bridge.pdf').read_bytes())==WILEY
    assert sha((folder/'bridge.npy').read_bytes())==BRIDGE
    base=np.array(read(folder/'bridge.json')['origin'])
    a=abs(np.load(folder/'bridge.npy',allow_pickle=False))
    maps={}
    for k in PANELS:
        q=register(a,raster(src,k),k,base)
        print(k,'coarse, alt, train, test',np.round([q['coarse'][0][0],q['alternative'],q['train'],q['check']],5),q['clip'],q['sigma'])
        print('fit',np.round(q['origin'],3),np.round(q['steps'],6))
        for label,p in q['observations'].items():
            print(label,np.round(p['pixel'],3),round(p['max_change'],2))
        maps[str(k)]=q
    dump(folder/'registration.json',maps)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--sources',type=Path,required=True)
    params=p.parse_args()
    run(params.folder,params.sources)
