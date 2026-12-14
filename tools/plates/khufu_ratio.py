"""Scale-invariant comparison of projected slopes in the same pair of figures.
See https://github.com/kravtsovd/giza-radar-check/issues/29#issuecomment-7676194429. This does not test a non-linear coordinate system.
"""
# both features of a section must use one coordinate map for this comparison.
from khufu_slope import (axis, get_tip, line, CONFIG, section, map_coordinates, np, Path, ArgumentParser, json,
                         hashlib, sample, pdf, P, ROOT, gaussian_filter)
PLAN=ROOT/'khufu_ratio_plan.json'
assert hashlib.sha256(PLAN.read_bytes()).hexdigest()=='31eda78fef67ac22b77cab20edd2f8187d0d401af9e01b3bd58fee1c3477a339'
Q=json.loads(PLAN.read_bytes())
PREV=ROOT/'khufu_slope.json'
assert hashlib.sha256(PREV.read_bytes()).hexdigest()==Q['locked']

def tan(deg):
    return float(np.tan(np.radians(deg)))

def compare(f,g):
    a,b=f['slope'],g['slope']
    opposite=a*b<0
    accept=opposite and f['passed_contrast'] and g['passed_contrast']
    nominal=[tan(x)/tan(y) for x in [29.99139,30.13064] for y in [19.29,19.55]]
    bounds=[tan(28)/tan(21),tan(32)/tan(16)]
    text=[tan(28)/tan(45),tan(32)/tan(39)]
    r=abs(b/a) if a else None
    d=dict(upper=a,lower=b,opposite=opposite,qualified=accept,ratio=r,nominal=nominal,film_range=bounds,
           text_with_lower_range=text,film_match=bounds[0]<=r<=bounds[1] if accept else None,
           text_with_lower_match=text[0]<=r<=text[1] if accept else None)
    if accept:
        # Normalized slopes u,v after sign reversal. Y = k*z + h*x, with horizontal step fixed.
        u,v=abs(a),-abs(b)
        k=(tan(19.4)+tan(30))/(u-v)
        h=tan(19.4)-u*k
        ratio0=tan(30)/tan(19.4)
        # A projected horizontal length scales as cos(angle). Parallel paths cancel exactly.
        factor=r/ratio0
        if factor<=1: oblique=dict(upper_deg=float(np.degrees(np.arccos(factor))),lower_deg=0.)
        else:oblique=dict(upper_deg=0.,lower_deg=float(np.degrees(np.arccos(1./factor))))
        assert np.allclose([u*k+h,v*k+h],[tan(19.4),-tan(30)])
        d.update(vertical_scale=k,shear=h,cosine_ratio_required=factor,
                 projection_if_one_aligned=oblique,upper_only_scale=tan(19.4)/u,lower_only_scale=-tan(30)/v)
    return d

def run(source,out):
    assert hashlib.sha256(source.read_bytes()).hexdigest()==P['sha256']
    result=dict(plan=hashlib.sha256(PLAN.read_bytes()).hexdigest(),source=P['sha256'],plots={})
    prior=json.loads(PREV.read_bytes())
    with pdf.open(source) as doc:
        for n,s in CONFIG['axes'].items():
            x,y=axis(s['x'],50),axis(s['y'],200)
            tip=get_tip(n,dict(s,tip=Q['tips'][n]),x,y)
            info=(x,y,tip,30.)
            frame=sample(doc,int(n))
            l,t,r,b=P['bounds_xyxy_exclusive'][n]
            field=frame[t:b,l:r]
            scalar,err=section.decode(field,frame,[s['bar'],t,b-1])
            contrast=(field[:,:,0].astype(float)-field[:,:,2])/510.+.5
            rec=dict(tip=tip)
            yy,xx=np.mgrid[1:Q['limit'][n]+1,50:501]
            u,v=x[0]*xx+x[1]-l,y[0]*yy+y[1]-t
            assert np.min(v)>-3 and np.max(v)<b-t and np.min(u)>0 and np.max(u)<r-l
            for feature,vv in [('bar',scalar),('red_blue',contrast)]:
                im=gaussian_filter(map_coordinates(vv,[v,u],order=1,mode='nearest'),[8,2])
                arrows=[line(im,info,lo,hi) for lo,hi in [(-40,110),(-20,60),(-60,160)]]
                for item in arrows:
                    for key in ['ratio_19_55','ratio_19_29','ratio_42','within']:
                        item.pop(key)
                    item['ratio_30']=item.pop('ratio_movie')
                upper=prior['plots'][n][feature]['arrow']
                comparison=[compare(a,b) for a,b in zip(upper,arrows)]
                rec[feature]=dict(arrow=arrows,relative=comparison)
                print(n,feature,tip['axis'],[(r['lower'],round(a['test'][0]['score'],4),
                       r['ratio'],r['qualified']) for a,r in zip(arrows,comparison)],flush=True)
            result['plots'][n]=rec
    out.write_text(json.dumps(result,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('source',type=Path)
    ap.add_argument('out',type=Path)
    run(**vars(ap.parse_args()))
