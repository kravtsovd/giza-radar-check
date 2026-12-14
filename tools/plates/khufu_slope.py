"""Read the two tagged lines in the printed axis units. See https://github.com/kravtsovd/giza-radar-check/issues/29#issuecomment-7676149466.
Origin in the native image top left. Pixel centers have integer coordinates.
"""
# the output plot, its printed tick numbers and the movie have different scales.
from khufu_maps import (np,Path,ArgumentParser,json,hashlib,sample,pdf,P,ROOT,gaussian_filter)
from scipy.stats import theilslopes
from scipy.ndimage import map_coordinates
import section
PLAN=ROOT/'khufu_slope_plan.json'
assert hashlib.sha256(PLAN.read_bytes()).hexdigest()=='30de013287af2a824da3ed273a445f556a780017ebd8a84b5e67083eb953e3a5'
CONFIG=json.loads(PLAN.read_bytes())

def axis(ticks,step):
    numbers=step*np.arange(1,len(ticks)+1)
    slope,offset=np.polyfit(numbers,ticks,1)
    error=np.abs(slope*numbers+offset-ticks)
    assert max(error)<2
    return [float(slope),float(offset),float(max(error))]

def get_tip(n,s,x,y):
    path=ROOT/'khufu_window.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='d692cddf1b4e981944fd069d12858470b24682ab9cc6be9f954767ec4021c751'
    pair=next(a['selected'] for a in json.loads(path.read_bytes())['rows']
          if (a['first'],a['second'])==(int(n),s['other']))
    assert pair['passing']
    a,b,c,d=pair['coeff']
    rect=lambda i:np.array(P['bounds_xyxy_exclusive'][str(i)],float)
    start,end=rect(n),rect(s['other'])
    tip=(np.array(s['tip'])+.5-end[:2])/(end[2:]-end[:2])
    if pair['flip']:tip[0]=1-tip[0]
    uv=(tip-[b,d])/[a,c]
    pix=uv*(start[2:]-start[:2])+start[:2]-.5
    return dict(raster=pix.tolist(),axis=((pix-[x[1],y[1]])/[x[0],y[0]]).tolist(),
                scales=[a,c],flip=bool(pair['flip']),tag_wh=(end[2:]-end[:2]).tolist(),
                source_wh=(start[2:]-start[:2]).tolist())

def angles(m,info):
    x,y,tip,movie=info
    scale=y[0]/x[0]
    translated=scale*np.prod([v[1]/v[0] for v in [tip['tag_wh'],tip['scales']]])*tip['source_wh'][0]/tip['source_wh'][1]
    def degrees(s):return float(np.degrees(np.arctan(abs(s))))
    def ratio(a):return float(np.tan(np.radians(a))/abs(m)) if m!=0 else None
    return dict(slope=float(m),angle=degrees(m),within=bool(39<=degrees(m)<=45),
        on_source=degrees(m*scale),on_tag=degrees(m*translated),ratio_42=ratio(42),
        ratio_movie=ratio(movie),ratio_19_55=ratio(19.55),ratio_19_29=ratio(19.29))

def peaks(z,info):
    rows=50+np.argmax(z[49:1000],axis=0)
    xx=np.arange(50,501)
    peaks=[]
    for a,b in [(200,400),(150,425),(100,450),(50,500)]:
        use=(xx>=a)&(xx<=b)
        m,c,_,_=theilslopes(rows[use],xx[use],method='joint')
        err=np.abs(rows[use]-(m*xx[use]+c))
        peaks.append(dict(range=[a,b],**angles(m,info),offset=float(c),
            median_error=float(np.median(err)),within25=int(np.sum(err<=25)),total=len(err)))
    return dict(peak_y=rows.tolist(),fits=peaks)

def line(z,info,lo,hi):
    x=np.arange(100,451)
    train=x//20%2==0
    x0,y0=info[2]['axis']
    m,dy=np.meshgrid(np.arange(-160,161)*.01,np.arange(lo,hi+1,2))
    m,dy=m.ravel(),dy.ravel()
    edge=y0+dy[:,None]+m[:,None]*(x[[0,-1]]-x0)
    good=(edge.min(axis=1)>=66)&(edge.max(axis=1)<=(len(z)-65))
    m,dy=m[good],dy[good]
    def scores(y,x):
        # Bilinear sampling at noninteger heights, horizontal positions are exact.
        left=np.minimum(np.floor(y).astype(int),len(z)-66)
        t=y-left
        def v(offset):
            return (1.-t)*z[left-1+offset,x-50]+t*z[left+offset,x-50]
        return v(0)-.5*(v(-65)+v(65))
    out=[]
    xt=x[train]
    for i in range(0,len(m),256):
        yp=y0+dy[i:i+256,None]+m[i:i+256,None]*(xt-x0)
        out.extend(scores(yp,xt).mean(axis=1))
    best=int(np.argmax(out))
    xs=x[~train]
    pred=y0+dy[best]+m[best]*(xs-x0)
    stats=[]
    for offset in (0,-150,-100,100,150):
        ys=pred+offset
        keep=(ys>=66)&(ys<=(len(z)-65))
        a=scores(ys[keep],xs[keep])
        stats.append(dict(shift=offset,available=len(a),score=float(a.mean()) if len(a) else None))
    v=stats[0]['score']
    accepted=v>.05 and all(r['score']<v for r in stats[1:] if 2*r['available']>=len(xs))
    return dict(window=[lo,hi],candidates=len(m),tip_dy=float(dy[best]),**angles(m[best],info),
        fit_score=float(out[best]),training=len(xt),test=stats,passed_contrast=bool(accepted))
def run(source,out):
    assert hashlib.sha256(source.read_bytes()).hexdigest()==P['sha256']
    result=dict(plan=hashlib.sha256(PLAN.read_bytes()).hexdigest(),source=P['sha256'],plots={})
    with pdf.open(source) as doc:
        for n,s in CONFIG['axes'].items():
            x,y=axis(s['x'],50),axis(s['y'],200)
            tip=get_tip(n,s,x,y)
            info=(x,y,tip,s['movie'])
            frame=sample(doc,int(n))
            l,t,r,b=P['bounds_xyxy_exclusive'][n]
            field=frame[t:b,l:r]
            scalar,err=section.decode(field,frame,[s['bar'],t,b-1])
            contrast=(field[:,:,0].astype(float)-field[:,:,2])/510.+.5
            rec=dict(axis_x=x,axis_y=y,tip=tip,bar_rgb_errors=np.percentile(err,[50,95]).tolist())
            yy,xx=np.mgrid[1:1251,50:501]
            u,v=x[0]*xx+x[1]-l,y[0]*yy+y[1]-t
            rec["first_axis_in_crop"]=int(1+np.sum(v[:,0]<0))
            assert np.min(v)>-3 and np.max(v)<b-t and np.min(u)>0 and np.max(u)<r-l
            for feature,vv in [('bar',scalar),('red_blue',contrast)]:
                im=gaussian_filter(map_coordinates(vv,[v,u],order=1,mode='nearest'),[8,2])
                p=peaks(im,info)
                arrow=[line(im,info,lo,hi) for lo,hi in [(-40,110),(-20,60),(-60,160)]]
                rec[feature]=dict(**p,arrow=arrow)
                print(n,feature,tip['axis'],[round(w['angle'],3) for w in p['fits']],
                    [(round(row['angle'],3),round(row['test'][0]['score'],4),row['passed_contrast']) for row in arrow],flush=True)
            result['plots'][n]=rec
    result['consistent']=all(rec['bar']['fits'][0]['within'] and rec['bar']['arrow'][0]['within']
        and rec['bar']['arrow'][0]['passed_contrast'] for rec in result['plots'].values())
    out.write_text(json.dumps(result,allow_nan=False,indent=1)+'\n')

if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('source',type=Path)
    ap.add_argument('out',type=Path)
    run(**vars(ap.parse_args()))
