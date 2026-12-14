"""Ground shaker on sampled Umbra phase histories using a common polar projection.
https://github.com/kravtsovd/giza-radar-check/issues/4#issuecomment-7691270802
Same chip positions as velocity.py. Use pulse_sample.py first. Data source CPHD identifiers in the index.
"""
from pulse_sample import np,Path,meta,read,dump,sha,identity,picks,argparse
from xml.etree.ElementTree import fromstring
from scipy import fft, special, optimize
import requests
C=299792458.
TAU=2*np.pi
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/4#issuecomment-7691270802'

def projection(xml,t,p,pt):
    doc=fromstring(xml)
    for r in doc.iter():r.tag=r.tag.split('}')[-1]
    z=meta(xml)
    g=lambda key:np.array([float(v.text) for v in doc.find(key)])
    co=g('ImageData/SCPPixel')
    w=g('GeoData/SCP/ECF')
    assert np.max(abs(p[:,30:33]-w))<.001
    off=(pt-co)*np.array([z['Grid/Row/SS'],z['Grid/Col/SS']])
    ang=np.polynomial.polynomial.polyval(t,z['pfa'])
    sf=np.polynomial.polynomial.polyval(ang,g('PFA/SpatialFreqSFPoly'))
    r=sf*np.cos(ang);a=sf*np.sin(ang)
    # Compare first-order path to the projection from the two platform positions, independent of the angle and frequency polynomials.
    ip,fp=g('PFA/IPN'),g('PFA/FPN')
    unit=0.
    for k in [1,16]:
        v=w-p[:,k:k+3]
        unit+=.5*v/np.linalg.norm(v,axis=1,keepdims=True)
    def dot(u,v):return np.sum(u*v,axis=-1)
    look=unit-fp*dot(unit,ip)[:,None]/dot(ip,fp)
    grid=np.stack([dot(look,g('Grid/'+k+'/UVectECF')) for k in ['Row','Col']],axis=1)
    err=np.max(abs(grid-np.stack([r,a],axis=1)))
    path=(r[:,None]*off[:,0]+a[:,None]*off[:,1])*(2/C)
    return path,off[:,0]*z['Grid/Row/KCtr'],r,a,err

def band(z,p,r,a):
    lo,hi=p[36:38]
    assert r>0
    lo=max(lo,.5*C*z['PFA/Krg1']/r)
    hi=min(hi,.5*C*z['PFA/Krg2']/r)
    if abs(a)>1.e-12:
        right,left=sorted([.5*C*z['PFA/Kaz1']/a,.5*C*z['PFA/Kaz2']/a])
        lo=max(lo,right);hi=min(hi,left)
    start,step=p[43:45]
    i,j=int(np.ceil((lo-start)/step)),int(np.floor((hi-start)/step))+1
    assert j>i>=0
    return i,j

# interpolate after removing the frequency at the centre of the RF vector. The carrier is put back analytically.
def screen(v,sl,tau,ctr,edge,step,verify=False):
    n=len(v)
    k=n//2
    i,j=sl
    assert j<=n
    N=fft.next_fast_len(n*2)
    y=np.zeros(N,dtype=complex)
    l=np.arange(i-k,j-k)
    y[l]=v[i:j]
    z=fft.ifft(y,workers=1)*N
    x=tau*step*N
    ix=np.floor(x[:,None]).astype(int)+np.arange(-20,22)
    h=ix-x[:,None]
    fac=np.sinc(h)*special.i0(15.*np.sqrt(np.maximum(0.,1-(h/21)**2)))/special.i0(15.)
    out=np.sum(z[ix%N]*fac,axis=1)
    out*=np.exp(1j*TAU*((edge+k*step)*tau-ctr))
    err=[]
    if verify:
        fx=edge+step*np.arange(i,j)
        for a in [0,1,16,32,33,66,98]:
            raw=np.sum(v[i:j]*np.exp(1j*TAU*(tau[a]*fx-ctr[a])))
            err.append(float(abs(raw-out[a])/max(abs(raw),np.linalg.norm(v[i:j]))))
    return out,err

def collect(folder,images,index,rc,fractions,i,n,seed):
    with requests.Session()as client:
        h,p,t,ok,base,m,z=identity(folder,images,index,i,client)
    made=folder/f'fetch{i}_{seed}_{n}.json'
    report=read(made)
    assert report['etag']==h['etag'] and report['url']==h['url']
    selected=picks(ok,n,seed)
    np.testing.assert_array_equal(selected,report['order'])
    raw=p[selected]
    ticks=t[selected]
    grid=np.vstack((rc,rc+fractions,rc))
    path,carrier,r,a,err=projection((images/f't{i}.xml').read_bytes(),ticks,raw,grid)
    path[:,66:]*=-1
    carrier[66:]*=-1
    values=[];tests=[];counts=[]
    for j,k in enumerate(selected):
        b=(folder/f't{i}'/f'{k}.bin').read_bytes()
        check=report['records'][str(k)]
        assert check==[base+k*m*8,len(b),sha(b)] and len(b)==8*m
        x=np.frombuffer(b,dtype='>c8')
        sub=band(z,raw[j],r[j],a[j])
        v,e=screen(x,sub,path[j],carrier,raw[j,43],raw[j,44],j in (0,n//5,n//2,3*n//4,n-1))
        tests.extend(e)
        counts.append(sub[1]-sub[0])
        values.append(v)
    X=np.array(values)
    assert np.isfinite(X).all() and max(tests)<1.e-6
    cert=dict(geometric_disagreement=err,selected=n,checks=len(tests),max_direct_residual=max(tests),
        mean_samples=np.mean(counts),min_samples=min(counts),max_samples=max(counts),
        input_sha256=sha(made.read_bytes()),order_sha256=sha(selected.astype('<i8').tobytes()))
    return ticks,X,z['Grid/Row/KCtr'],cert

def dot(x,y):return np.einsum('ij,ij->j',x,y)
def fit(v,t,k,truth):
    f=np.arange(50,501)*.01
    y=t-t.mean()
    y=y/np.linalg.norm(y)
    def residual(x):
        return x-x.mean(axis=0)-np.outer(y,np.sum(x*y[:,None],axis=0))
    z=v/v.mean(axis=0)
    U=residual(np.column_stack((-z.imag,z.real)))
    norm=dot(U,U)
    theta=TAU*np.outer(t,f)
    C=residual(np.cos(theta));S=residual(np.sin(theta))
    xx=dot(C,C);xy=dot(C,S);yy=dot(S,S)
    det=xx*yy-xy*xy
    assert det.min()>0
    with np.errstate(all='ignore'):
        cx=C.T@U;sy=S.T@U
    b1=(yy[:,None]*cx-xy[:,None]*sy)/det[:,None]
    b2=(xx[:,None]*sy-xy[:,None]*cx)/det[:,None]
    q=(cx*b1+sy*b2)/norm
    assert np.isfinite(q).all() and q.min()>=-1e-10 and q.max()<1.00000001
    a0=np.hypot(b1[150],b2[150])
    beta=np.array([optimize.brentq(lambda u:2*special.j1(u)/special.j0(u)-a,0,2.40482555) for a in a0])
    mm=beta*1000/(TAU*k*np.sqrt(2))
    peaks=f[np.argmax(q,axis=0)]
    r=q[150]
    count=int((r[0]>r[1:33]).sum())
    hit=bool(abs(peaks[0]-2.)<=.1000001 and count>=31 and r[0]>r[33])
    assert np.isclose(f[150],2.)
    return dict(peak_hz=peaks[:33],peak_power=q[:,:33].max(axis=0),real_peak_hz=peaks[33:],
        score=r[:33],real_score=r[33:],beaten=count,frequency_check=hit,first_harmonic=a0[:33],
        rms_mm=mm[:33],physical_reference_rms_mm=truth,amplitude_check=bool(abs(mm[0]/truth-1.)<=.25),
        reference_fraction=abs(v.mean(axis=0))/np.sqrt(np.mean(abs(v)**2,axis=0)),
        target_peak_coefficients=[b1[150,0],b2[150,0]])

def check(px,data):
    raw=data[1:]
    image=px[1:]
    x=raw/np.linalg.norm(raw)
    y=image/np.linalg.norm(image)
    c=abs(np.vdot(x,y))
    factor=np.vdot(x,y)*np.linalg.norm(image)/np.linalg.norm(raw)
    fitted=factor*data
    return dict(complex_match=c,magnitudes=np.corrcoef(abs(x),abs(y))[0,1],
        normalized_residual=np.linalg.norm(y-x*np.vdot(x,y)),calibration=[factor.real,factor.imag],
        pass_check=bool(c>=.70),neighbors=32,image_magnitude=abs(px),
        predicted_magnitude=abs(fitted),phase_difference=np.angle(fitted*px.conj()))

def run(a):
    src=a.sicd/'velocity.json'
    j=read(src)
    out={}
    for i,reference in [(2,1.65),(3,.52)]:
        b=j['trials'][str(i)]
        rc=np.array(b['source']['position_rc'])
        sub=np.array(b['aperture']['static_fractional_offset'])
        img=a.sicd/f't{i}.npy'
        assert sha(img.read_bytes())==b['source']['chip']
        at=rc-np.array(read(img.with_suffix('.json'))['origin'])
        px=np.load(img,allow_pickle=False)[tuple(at.T)].astype(complex)
        ticks,X,k,cert=collect(a.folder,a.sicd,a.index,rc,sub,i,a.count,a.seed)
        print(i,cert,flush=True)
        assert cert['geometric_disagreement']<1e-7
        pos,frac,opp=np.split(X,3,axis=1)
        cal=check(px,pos.mean(axis=0))
        reverse=check(px,opp.mean(axis=0))
        trial=fit(frac,ticks,k,reference)
        secondary=fit(pos,ticks,k,reference)
        print('image',cal['complex_match'],cal['magnitudes'],'opposite',reverse['complex_match'])
        for label,q in [('subpixel',trial),('native',secondary)]:
            print(label,q['peak_hz'][0],q['score'][0],q['real_score'][0],q['beaten'],q['rms_mm'][0],q['frequency_check'],q['amplitude_check'])
        out[i]=dict(input=cert,calibration=cal,opposite=reverse,primary=trial,at_pixel=secondary)
        if a.cache:
            np.savez_compressed(a.folder/f'trace{i}_{a.seed}_{a.count}.npz',t=ticks,spectra=X,k=k)
    dump(a.out,dict(plan=PLAN,program_sha256=sha(Path(__file__).read_bytes()),selection_sha256=sha(src.read_bytes()),trials=out))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['folder','sicd','index','out']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--count',type=int,default=512)
    p.add_argument('--seed',type=int,default=130147)
    p.add_argument('--cache',action='store_true')
    run(p.parse_args())

