"""Check if the display coordinates of Tag 3 are invariant between two printed overlays.
See https://github.com/kravtsovd/giza-radar-check/issues/29#issuecomment-7675980736 and khufu_transfer_plan.json.
"""
# independently register colored texture on all three edges of the comparison triangle.
from khufu_maps import np,Path,ArgumentParser,json,hashlib,sample,pdf,P,ROOT,itertools,gaussian_filter,cv2
from khufu_mark import B,H,Q
import section
PLAN=ROOT/'khufu_transfer_plan.json'
assert hashlib.sha256(PLAN.read_bytes()).hexdigest()=='75cf52a31f431c5e49d99cfdf4864fc7b2a60b1fe041f2c56cbb2fa3a48ce20b'
N=512
A=np.array([0,89,1306,1155],float)
Z=np.array(P['bounds_xyxy_exclusive']['54'],float)
def table():
    p=ROOT/'khufu_window.json'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='d692cddf1b4e981944fd069d12858470b24682ab9cc6be9f954767ec4021c751'
    row=next(x['selected'] for x in json.loads(p.read_bytes())['rows'] if (x['first'],x['second'])==(24,54))
    assert row['passing'] and not row['flip']
    a,b,c,d=row['coeff']
    return np.array([[a,c],[b,d]])
def ident():return np.array([[1.,1.],[0.,0.]])
def apply(k,xy):return xy*k[0]+k[1]
def invert(k):return np.array([1./k[0],-k[1]/k[0]])
def together(first,then):return np.array([first[0]*then[0],apply(then,first[1])])
def patch_image(panel,bounds,green):
    x,y,m,n=np.array(bounds,int)
    r,g,b=cv2.split(cv2.resize(panel[y:n,x:m],(N,N),interpolation=cv2.INTER_AREA).astype('f'))
    f=g-.5*(r+b) if green else r-b
    detail=gaussian_filter(f,1.2)-gaussian_filter(f,6.)
    cap=4*1.4826*np.median(abs(detail-np.median(detail)))
    return np.clip(detail,-cap,cap)

def matches(first,second,init):
    y,x=np.mgrid[:N,:N]
    uv=apply(init,(np.dstack((x,y))+.5)/N)*N-.5
    warped=cv2.remap(second,uv.astype('f'),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    points=[]
    for i,j in itertools.product(range(12),repeat=2):
        x,y=np.rint(58+np.array([i,j])*395/11).astype(int)
        left,top=max(0,x-68),max(0,y-68)
        field=warped[top:y+69,left:x+69]
        patch=first[y-20:y+21,x-20:x+21]
        z=cv2.matchTemplate(field,patch,cv2.TM_CCOEFF_NORMED)
        q=left+20+np.arange(z.shape[1])
        p=top+20+np.arange(z.shape[0])
        # Do not admit a shifted template with zeros beyond the actual second rectangle.
        for dim,grid in enumerate([q,p]):
            a=apply(init,((grid-20+.5)/N)[:,None])[:,dim]
            b=apply(init,((grid+20+.5)/N)[:,None])[:,dim]
            bad=(a<.5/N)|(b>1-.5/N)
            if dim:z[bad,:]=-2
            else:z[:,bad]=-2
        u,v=np.unravel_index(np.argmax(z),z.shape)
        u1=(np.array([x,y])+.5)/N
        v1=apply(init,(np.array([q[v],p[u]])+.5)/N)
        points.append([*u1,*v1,float(z[u,v]),(i+j)%2,2*(i>=6)+(j>=6)])
    return np.array(points)

def fit(z,exclude=-1):
    x,y=z[:,:2],z[:,2:4]
    train=(z[:,5]==0)&(z[:,4]>=.45)&(z[:,6]!=exclude)
    if train.sum()<2:return None
    pairs=np.array(list(itertools.combinations(np.flatnonzero(train),2)))
    l,r=pairs[np.min(abs(x[pairs[:,0]]-x[pairs[:,1]]),axis=1)>.08].T
    if len(l)==0:return None
    a=(y[r]-y[l])/(x[r]-x[l])
    b=y[l]-a*x[l]
    ok=((a>.6)&(a<1.4)).all(axis=1)
    if not ok.any():return None
    a,b=a[ok],b[ok]
    delta=N*np.max(np.abs(a[:,None]*x[train]+b[:,None]-y[train]),axis=2)
    # Prefer the widest consensus, then the smallest capped absolute error.
    q=int(np.argmax((delta<=3).sum(axis=1)-np.minimum(3.,delta).mean(axis=1)/4))
    k=np.array([a[q],b[q]])
    for _ in range(8):
        diff=N*np.max(np.abs(apply(k,x)-y),axis=1)
        use=train&(diff<=3.)
        if use.sum()<2 or np.min(np.ptp(x[use],axis=0))<.05:break
        k=np.array([np.linalg.lstsq(np.column_stack((x[use,i],np.ones(use.sum()))),y[use,i],rcond=None)[0] for i in range(2)]).T
    diff=N*np.max(np.abs(apply(k,x)-y),axis=1)
    gate=(diff<=3)&(z[:,4]>=.45)
    h=gate&(z[:,5]==1)
    nt=int((gate&train).sum())
    nh=int(h.sum())
    span=np.ptp(x[h],axis=0) if h.any() else np.zeros(2)
    return dict(train=nt,test=nh,span=span.tolist(),fit=k.tolist(),passed=bool(nt>=20 and nh>=20 and min(span)>=.5),
                held_error=float(np.median(diff[h])) if h.any() else None,
                held_correlation=float(np.median(z[h,4])) if h.any() else None)

def convert(south,h):
    spec=Q['points']['54']
    x,y,r,_=spec['crop']
    scale=(r-x)/spec['width']
    dst=np.array([spec['right']-south*(spec['right']-spec['left'])/B,
                  spec['base']-h*(spec['base']-spec['apex'])/H])
    return ((dst+.5)*scale+np.array([x,y])-Z[:2])/(Z[2:]-Z[:2])
def back(mapped):
    px,py=mapped*(A[2:]-A[:2])+A[:2]-.5
    (l,base),(_,top),(r,_)=section.PLAN['pyramid']['ideal_vertices']
    return dict(panel_a=[px,py],south_m=(r-px)*B/(r-l),height_m=(base-py)*H/(base-top),floor_scale_m=43*(base-py)/(base-626))
def join(links):
    links=[link if link and link['passed'] else None for link in links]
    p,q,d=links
    route={}
    # A true tip on the raw second picture is independent of either line scale.
    tip=(np.array([2687,841])+.5-Z[:2])/(Z[2:]-Z[:2])
    if p and q:route['via_plain']=together(invert(np.array(q['fit'])),np.array(p['fit']))
    if d:route['direct']=np.array(d['fit'])
    result={}
    for name,coeff in route.items():
        ref=back(apply(coeff,tip))
        reference=[]
        for h in [0,43,55,90]:
            ref0=convert(B/2,h)
            dest=back(apply(coeff,ref0))
            reference.append(dict(original_height=h,**dest))
        f=Q['points']['54']
        floor=H*(f['base']-f['king'])/(f['base']-f['apex'])
        check=back(apply(coeff,convert(B/2,floor)))
        result[name]=dict(map=coeff.tolist(),tip=ref,heights=reference,floor54_to_24a=check)
    if len(route)==2:
        uu,vv=(result[l]['tip'] for l in route)
        result['discrepancy_m']=float(np.hypot(uu['south_m']-vv['south_m'],uu['height_m']-vv['height_m']))
    return result

def run(source,out):
    assert hashlib.sha256(source.read_bytes()).hexdigest()==P['sha256']
    result=dict(plan=hashlib.sha256(PLAN.read_bytes()).hexdigest(),source=P['sha256'])
    with pdf.open(source) as d:
        fig,other=sample(d,24),sample(d,54)
    for channel,green in [('red_blue',False),('green',True)]:
        f=patch_image(fig,P['bounds_xyxy_exclusive']['24'],green)
        a=patch_image(fig,A,green)
        z=patch_image(other,Z,green)
        links={}
        for key,l,r,k in [('24b_24a',f,a,ident()),('24b_54b',f,z,table()),('54b_24a',z,a,invert(table()))]:
            rows=matches(l,r,k)
            model=fit(rows)
            print(channel,key,model,flush=True)
            links[key]=dict(rows=rows.tolist(),model=model,
                            quarters=[fit(rows,i) for i in range(4)])
        result[channel]=dict(links=links,comparison=join([v['model'] for v in links.values()]),
            sensitivity=[join([v['quarters'][i] for v in links.values()]) for i in range(4)])
        print(channel,list(result[channel]['comparison']))
    out.write_text(json.dumps(result,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('source',type=Path)
    ap.add_argument('out',type=Path)
    run(**vars(ap.parse_args()))

