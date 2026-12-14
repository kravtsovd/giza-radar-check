"""Estimate small independent crop corrections before measuring common texture.
https://github.com/kravtsovd/giza-radar-check/issues/29#issuecomment-7693883652
Inputs are the two original PDFs and the same seven 1280 by 720 frames used in khufu_broadcast.py.
"""
from khufu_broadcast import CROPS,process,PLAN as FIRST
from khufu_maps import (P,pdf,Path,np,hashlib,TRAIN,TEST,SHAPE,maps,sample,variants,corr,decode,
                        cv2,gaussian_filter,json,ArgumentParser)
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/29#issuecomment-7693883652'
SLIDES='https://corradomalangaexperience.com/wp-content/uploads/KHUFU-LIVORNO-2022-low.pdf'
DECK='f2087d3e95c8d44caa3e54363e74958126dcdfe7fdc40b8fee8a493756981be4'
MODELS={39:[12,140,2042,1866],42:[0,72,2366,1736],44:[20,118,1966,1838]}
PANELS={'a':[0,8,248,181],'b':[258,8,506,181]}
SIDE=SHAPE-1
Y,X=np.indices((SHAPE,SHAPE),dtype='f')
MASK=np.zeros(X.shape,dtype='u1')
MASK.ravel()[TRAIN]=1
XY=(X.ravel()[TRAIN],Y.ravel()[TRAIN])
WEIGHT=np.stack([1-XY[0]/SIDE,XY[0]/SIDE,1-XY[1]/SIDE,XY[1]/SIDE],axis=2).reshape(-1,4)
def layer(v,rect=None,model=False):
    if rect is not None:
        l,t,r,b=rect
        v=v[t:b,l:r]
    q=cv2.cvtColor(v,cv2.COLOR_RGB2GRAY).astype('f') if model else decode(v)
    z=cv2.resize(q,(SHAPE,SHAPE),interpolation=cv2.INTER_AREA).astype(float)
    return np.stack([z,gaussian_filter(z,.85,mode='reflect')-gaussian_filter(z,3.,mode='reflect')])

def coords(p,x=X,y=Y):
    a,b,c,d=p.astype('f')
    return x+(a+(b-a)*(x/SIDE)),y+(c+(d-c)*(y/SIDE))

def remap(z,xy):
    return cv2.remap(z,*xy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)

def unit(z):
    q=z.ravel().astype(float)
    q-=q.mean()
    s=max(1.e-12,np.linalg.norm(q))
    return q/s,s

# tune once per direction on alternating cells. Test cells never choose the warp.
def register(target,v):
    y=np.ascontiguousarray(v,dtype='f')
    trial=cv2.matchTemplate(cv2.copyMakeBorder(y,4,4,4,4,cv2.BORDER_REFLECT),
                target,cv2.TM_CCOEFF_NORMED,mask=MASK)
    j,i=np.unravel_index(np.argmax(np.nan_to_num(trial,nan=-2)),trial.shape)
    p=np.array([int(i)-4]*2+[int(j)-4]*2,dtype=float)
    a,_=unit(target.ravel()[TRAIN])
    gradient=np.stack([y,cv2.Sobel(y,-1,1,0,ksize=3,scale=.125),cv2.Sobel(y,-1,0,1,ksize=3,scale=.125)],axis=2)
    top=-2.
    for it in range(10):
        arr=remap(gradient,coords(p,*XY)).reshape(-1,3)
        b,s=unit(arr[:,0])
        r=float(np.sum(a*b))
        assert np.isfinite(r) and abs(r)<=1.000001
        if r<=top+1e-7:break
        top=r
        best=p.copy()
        jac=WEIGHT*arr[:,[1,1,2,2]]/s
        jac-=jac.mean(axis=0)
        jac-=np.outer(b,np.einsum('i,ij->j',b,jac))
        delta=np.linalg.solve(np.einsum('ij,ik->jk',jac,jac)+np.eye(4)*1e-7,np.einsum('ij,i->j',jac,a-b))
        p=np.clip(p+np.clip(delta,-1.5,1.5),-4.,4.)
        if np.linalg.norm(p-best)<.005:break
    return top,best

def measure(x,y):
    xx=x[1].ravel()
    choices=list(variants(y))
    fits=[register(x[1].astype('f'),v[1]) for _,_,v in choices]
    ix=int(np.argmax([f[0] for f in fits]))
    flip,turn,z=choices[ix]
    warp=[remap(v[1],coords(p)) for (_,_,v),(_,p) in zip(choices,fits)]
    tests=[corr(xx[TEST],v.ravel()[TEST]) for v in warp]
    displaced=[corr(xx[TEST],np.roll(warp[ix],s,axis=ax).ravel()[TEST]) for s in (-24,24) for ax in (0,1)]
    best=max(displaced+tests[:ix]+tests[ix+1:])
    raw=corr(x[0].ravel()[TEST],remap(z[0],coords(fits[ix][1])).ravel()[TEST])
    agreements=corr(xx[TEST],warp[ix].ravel()[TEST],True)
    count=int(np.count_nonzero(agreements>.20))
    ok=(raw>=.75 and tests[ix]>=.4 and count>=20 and tests[ix]-best>=.15)
    return dict(flip=flip,turns_ccw=turn,train=fits[ix][0],held=tests[ix],raw=raw,cells=count,
                best_control=best,passing=ok,orientations=tests,displacements=displaced,
                training=[r for r,_ in fits],edge_offsets_xy=[p.tolist() for _,p in fits])
def compare(label,v,templates):
    rows=[dict(figure=i,**measure(v,u)) for i,u in templates.items()]
    rows.sort(key=lambda r:-r['train'])
    w=rows[0]
    print(label,w['figure'],w['flip'],w['turns_ccw'],[round(float(w[k]),4)for k in ('train','raw','held','best_control')],w['cells'],w['passing'],
              'next',[(u['figure'],round(float(u['train']),3),round(float(u['held']),3))for u in rows[1:4]],'other pass',[u['figure']for u in rows[1:]if u['passing']])
    return dict(rows=rows,held_margin_over_other_templates=w['held']-max(r['held']for r in rows[1:]))

def main(a):
    source=hashlib.sha256(a.pdf.read_bytes()).hexdigest()
    assert source==P['sha256'] and hashlib.sha256(a.deck.read_bytes()).hexdigest()==DECK
    with pdf.open(a.pdf) as p:
        templates={int(k):maps(p,int(k)) for k in P['bounds_xyxy_exclusive']}
        models={i:layer(sample(p,i),bounds,True)for i,bounds in MODELS.items()}
    deck={}
    with pdf.open(a.deck) as p:
        for n,ref in [(33,260),(34,264)]:
            assert any(im[0]==ref for im in p[n-1].get_images())
            q=pdf.Pixmap(p,ref)
            assert q.n==3
            deck[n]=np.frombuffer(q.samples,'u1').reshape(q.height,q.width,3)
    images={}
    hashes={}
    for t in CROPS:
        images[t],hashes[t]=process(a.frames,t)
    tests={t:compare(t,v,templates)for t,v in images.items() if t!=860}
    controls=compare('repeat',images[881],{'860s':images[860],'Livorno33':layer(deck[33])})
    p33=compare('Livorno33',layer(deck[33]),templates)
    p34a=compare('Livorno34a',layer(deck[34],PANELS['a'],True),models)
    p34b=compare('Livorno34b',layer(deck[34],PANELS['b']),{n:templates[n]for n in MODELS})
    enabled=all(r['passing']for r in controls['rows']) and p34a['rows'][0]['figure']==42 and p34a['rows'][0]['passing']
    summary=dict(plan=PLAN,earlier=FIRST,paper=source,slides=SLIDES,deck=DECK,video='mKJ6jplGJgw',
                 frames=hashes,boxes=CROPS,panels=PANELS,model_boxes=MODELS,
                 controls_pass=enabled,repeat=controls,slide33=p33,slide34a=p34a,slide34b=p34b,tests=tests)
    a.out.write_text(json.dumps(summary,separators=(',',':'),allow_nan=False)+'\n')

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('pdf',type=Path)
    p.add_argument('deck',type=Path)
    p.add_argument('frames',type=Path)
    p.add_argument('out',type=Path)
    main(p.parse_args())
