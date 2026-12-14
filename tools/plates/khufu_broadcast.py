"""Check whole maps in a November broadcast against a fixed journal library.
https://github.com/kravtsovd/giza-radar-check/issues/29#issuecomment-7693773142
Broadcast: https://www.youtube.com/watch?v=mKJ6jplGJgw
Use the journal PDF specified by khufu_maps_plan.json and JPEG files NNNNNN.jpg in a frame directory.
"""
from khufu_maps import (P,pdf,Path,np,hashlib,TRAIN,TEST,SHAPE,maps,score,decode,
                       cv2,gaussian_filter,json,ArgumentParser)
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/29#issuecomment-7693773142'
CROPS={820:[324,199,1182,652],
       881:[122,172,1135,714],
       920:[648,123,1276,564],
       980:[242,217,935,582],
       1010:[564,251,1252,608],
       1220:[558,214,975,622],860:[340,210,1154,654]}
def process(folder,t):
    img=folder/f'{t:06d}.jpg'
    y=cv2.cvtColor(cv2.imread(str(img)),cv2.COLOR_BGR2RGB)
    assert y.shape==(720,1280,3)
    x0,y0,x1,y1=CROPS[t]
    a=decode(y[y0:y1,x0:x1])
    z=cv2.resize(a,(SHAPE,SHAPE),interpolation=cv2.INTER_AREA).astype(float)
    return np.stack((z,gaussian_filter(z,.85,mode='reflect')-gaussian_filter(z,3.,mode='reflect'))),hashlib.sha256(img.read_bytes()).hexdigest()

def main(a):
    source=hashlib.sha256(a.pdf.read_bytes()).hexdigest()
    assert source==P['sha256']
    with pdf.open(a.pdf) as p:
        templates={int(k):maps(p,int(k)) for k in P['bounds_xyxy_exclusive']}
    results={}
    images={}
    hashes={}
    for t in CROPS:
        images[t],hashes[t]=process(a.frames,t)
    for t,v in images.items():
        if t==860:continue
        # preserve the entire trained list even when the best held image differs.
        rows=[dict(figure=i,**score(v,u)) for i,u in templates.items()]
        rows.sort(key=lambda r:-r['train'])
        w=rows[0]
        print(t,w['figure'],w['flip'],w['turns_ccw'],[round(float(w[k]),4)for k in ('train','raw','held','best_control')],w['cells'],w['passing'],
              'next',[(u['figure'],round(float(u['train']),3),round(float(u['held']),3))for u in rows[1:4]],'other pass',[u['figure']for u in rows[1:]if u['passing']])
        results[t]=dict(rows=rows,held_margin_over_other_templates=w['held']-max(r['held']for r in rows[1:]))
    check=score(images[881],images[860])
    print('repeat',check['passing'],check['held'],check['raw'],check['cells'])
    on=check['passing'] and results[920]['rows'][0]['figure']==39 and results[920]['rows'][0]['passing']
    summary=dict(plan=PLAN,paper=source,video='mKJ6jplGJgw',frames=hashes,boxes=CROPS,
                 enabled=on,repeat=check,tests=results)
    a.out.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('pdf',type=Path)
    p.add_argument('frames',type=Path)
    p.add_argument('out',type=Path)
    main(p.parse_args())

