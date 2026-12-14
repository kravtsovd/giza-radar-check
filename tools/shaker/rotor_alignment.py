"""Test a frozen image alignment prediction on two intermediate and four extrapolated angles.
https://github.com/kravtsovd/giza-radar-check/issues/30#issuecomment-7675291617
"""
# use the same 24 residuals for every image patch. Neither fitted coordinates nor motion measurements enter the evaluation.
from rotor_scale import *
NEW=[[-2050,-1180],[-1825,-1480],[-1710,-1005],[-1180,-1090],[-925,670],[455,-1270],[1215,940],[1900,1200]]
ANGLES=[-0.123,-0.087,-0.035,0.035,0.087,0.123]
DESIGN=Path(__file__).with_name('rotor_alignment_plan.txt')
assert r.sha(DESIGN)=='cc633e4e567380596c7150fd7af45935eeb54cecbe90645508dfb45a793c5e40'

def basis(sc,rc):
    rg,az=sc.g['scene_reference_point_row_col']
    return [1.,(rc[0]-az)*sc.g['col_sample_spacing'],(rc[1]-rg)*sc.g['row_sample_spacing']]
def fit(st,proof):
    path=proof/'rotor_training.json'
    raw=json.loads(path.read_bytes())
    used=np.array([-.06,0.,.06])
    z=makegrid(st,TEST)
    train=[]
    for t in used:
        pairs=[q for q in raw if q['angle']==t]
        assert [q['point'] for q in pairs]==z['rc'].tolist()
        a=np.array([basis(st['sc'],row['point']) for row in pairs])
        y=np.array([row['est'] for row in pairs])
        v=np.linalg.lstsq(a,y,rcond=None)[0]
        train.append(v)
    coef=np.linalg.solve(np.vander(used,N=3,increasing=True),np.asarray(train).reshape(3,6))
    assert np.allclose(np.vander(used,N=3,increasing=True)@coef,np.asarray(train).reshape(3,6))
    return coef,r.sha(path)
def run(folder,proof):
    st,src=get(folder)
    sc=st['sc']
    grid=makegrid(st,NEW)
    model,training=fit(st,proof)
    du,dv=[round(8/sc.g[k+'_sample_spacing']) for k in ['col','row']]
    image=[fft.fft2(sc.read(rc-np.array(SHAPE)//2,SHAPE),workers=1) for rc in grid['rc']]
    report=dict(source=src,plan=r.sha(DESIGN),training=training,coefficients=model.tolist(),source_program=r.sha(Path(__file__)),azimuth_multiplier=AZ,range_lag_px=LAG,
                header_hz=r.DF,trial_hz=ALT,carrier_hz=r.FREF,sites_m=NEW,rows=[],verified=True,counts=[])
    for angle in ANGLES:
        p2=np.array([1.,angle,angle**2])
        predicted=np.array([basis(sc,rc) for rc in grid['rc']])@(p2@model).reshape(3,2)
        raw,ref=raw_view(dict(st,step=ALT),grid,angle)
        orig,tag=raw_view(st,grid,angle)
        assert ref['sha256']==tag['sha256']
        count=0
        for i,(rc,img,delta) in enumerate(zip(grid['rc'],image,predicted)):
            read=angular_image(img,sc,angle,rc,AZ,LAG)
            patch=read(delta)
            m=pair(raw[0,i],patch)
            c=m['coherence']
            off=[coh(raw[0,i],read(delta+k)) for k in [(-du,0),(du,0),(0,-dv),(0,dv)]]
            opp=coh(raw[0,i],angular_image(img,sc,-angle,rc,AZ,LAG)(delta))
            wrong=coh(raw[1,i].conj(),patch)
            base=coh(orig[0,i],patch)
            reverse_header=coh(orig[1,i].conj(),patch)
            win=bool(c>=.55 and m['rho']>=.55 and c>max(off+[opp,wrong,base]))
            count+=int(win)
            m.update(i=i,center=rc.tolist(),angle=angle,predicted_shift_px=delta.tolist(),opposite=opp,reversed=wrong,displaced=off,nominal=base,
                reverse_nominal=reverse_header,uncorrected=coh(raw[0,i],read()),passed=win,raw=ref)
            print(i,angle,*[round(k,4) for k in (c,m['rho'],base,max(off+[opp,wrong]))],win,flush=True)
            report['rows'].append(m)
        report['counts'].append(count)
        report['verified']&=count>=6
    sc.f.close()
    print('counts',report['counts'],report['verified'])
    (proof/'rotor_alignment.json').write_text(json.dumps(report,default=clean,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('proof',type=Path)
    a=p.parse_args()
    run(a.folder,a.proof)

