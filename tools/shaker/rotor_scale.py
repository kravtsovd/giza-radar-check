"""Cross-check an alternative CPHD sampling grid against held image angles.
See https://github.com/kravtsovd/giza-radar-check/issues/30#issuecomment-7675253565.
Reuses the same angle and displacement checks as the Giza pulse comparison.
"""
# decide on one frequency grid from image agreement before repeating the movement checks.
from rotor_sign_field import get,makegrid,raw_view,SHAPE,Path,r,np,fft,ArgumentParser,json
from native import coh
from pixel_map import angular_image,pair

TEST=[[-2010,-1250],[-1850,-1330],[-1510,-1530],[-1250,-615],[-670,780],[650,-605],[1150,1120],[1620,-950]]
AZ=1.004334034927646
LAG=-11.
ALT=19531.25
PLAN=Path(__file__).with_name('rotor_scale_plan.txt')
assert r.sha(PLAN)=='1bee230bcc1a125a04d1f7a5e165fbb2ae17a3ddb1122e57b989a5e6b534188b'
def clean(d):
    if isinstance(d,np.generic):return d.item()
    if isinstance(d,np.ndarray):return d.tolist()
    raise TypeError(type(d))
def run(folder,proof):
    st,src=get(folder)
    sc=st['sc']
    grid=makegrid(st,TEST)
    g=sc.g
    du,dv=[round(8/g[k+'_sample_spacing']) for k in ['col','row']]
    image=[fft.fft2(sc.read(rc-np.array(SHAPE)//2,SHAPE),workers=1) for rc in grid['rc']]
    report=dict(source=src,selection=r.sha(PLAN),azimuth_multiplier=AZ,range_lag_px=LAG,
                header_hz=r.DF,trial_hz=ALT,carrier_hz=r.FREF,sites_m=TEST,rows=[],verified=True,counts=[])
    for angle in (-.06,.06):
        raw,ref=raw_view(dict(st,step=ALT),grid,angle)
        first,tag=raw_view(st,grid,angle)
        assert ref['sha256']==tag['sha256']
        count=0
        for i,(rc,img) in enumerate(zip(grid['rc'],image)):
            read=angular_image(img,sc,angle,rc,AZ,LAG)
            patch=read()
            m=pair(raw[0,i],patch)
            c=m['coherence']
            off=[coh(raw[0,i],read(k)) for k in [(-du,0),(du,0),(0,-dv),(0,dv)]]
            opp=coh(raw[0,i],angular_image(img,sc,-angle,rc,AZ,LAG)())
            wrong=coh(raw[1,i].conj(),patch)
            orig=coh(first[0,i],patch)
            win=bool(c>=.55 and m['rho']>=.55 and c>max(off+[opp,wrong,orig]))
            count+=int(win)
            m.update(i=i,center=rc.tolist(),angle=angle,opposite=opp,reversed=wrong,displaced=off,nominal=orig,passed=win,raw=ref)
            print(i,angle,*[round(k,4) for k in (c,m['rho'],orig,max(off+[opp,wrong]))],win,flush=True)
            report['rows'].append(m)
        report['counts'].append(count)
        report['verified']&=count>=6
    sc.f.close()
    print('counts',report['counts'],report['verified'])
    (proof/'rotor_scale.json').write_text(json.dumps(report,default=clean,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('proof',type=Path)
    a=p.parse_args()
    run(a.folder,a.proof)

