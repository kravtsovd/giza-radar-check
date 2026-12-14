"""Trace model labels to the displayed maps in the original journal PDF.
No native radar arrays are used. Read the numbered rectangles and rule in khufu_maps_plan.json.
https://github.com/kravtsovd/giza-radar-check/issues/29#issuecomment-7675694171
"""
# matching on fresh spatial cells prevents a fitted direction from being its own scoring criterion.
from argparse import ArgumentParser
from pathlib import Path
import json,hashlib,itertools
import numpy as np
from scipy.ndimage import gaussian_filter
import cv2
import pymupdf as pdf
cv2.setNumThreads(1)
ROOT=Path(__file__).resolve().parent
PLAN=ROOT/'khufu_maps_plan.json'
assert hashlib.sha256(PLAN.read_bytes()).hexdigest()=='0f57d66073ade4e507aa6ef469a6ac23c36a4b9aafd8272fec408cdd1403880d'
P=json.loads(PLAN.read_bytes())
INFO=json.loads((ROOT/'pdf_results.json').read_bytes())['journal']
SHAPE=192
SIZE=16
REF=[(49,50),(51,53)]
def cells():
    indices=np.arange(SHAPE**2).reshape(SHAPE,SHAPE)
    out=indices.reshape(8,24,8,24).transpose(0,2,1,3)[:,:,4:20,4:20]
    a,b=np.indices((8,8))
    return [out[(a+b)%2==j].reshape(32,SIZE**2) for j in (0,1)]
TRAIN,TEST=cells()

def sample(doc,n):
    spec=INFO['figures'][n-1]
    assert spec['figure']==n
    q=pdf.Pixmap(doc,spec['xref'])
    assert q.n==3 and hashlib.sha256(q.samples_mv).hexdigest()==spec['pixels']
    return np.frombuffer(q.samples,'u1').reshape(q.height,q.width,3)

def decode(img):
    h,s,v=cv2.split(cv2.cvtColor(img.astype('f')/255,cv2.COLOR_RGB2HSV))
    h[h>300]=0
    z=1-np.clip(h,0,240)/240
    z+=np.minimum(.25,.5*(1-v))*((h<=10).astype('f')-(h>=230).astype('f'))
    good=s>=.14
    z[~good]=np.median(z[good])
    return z

def maps(doc,n):
    x,y,a,b=P['bounds_xyxy_exclusive'][str(n)]
    q=decode(sample(doc,n)[y:b,x:a])
    z=cv2.resize(q,(SHAPE,SHAPE),interpolation=cv2.INTER_AREA).astype(float)
    return np.stack((z,gaussian_filter(z,.85,mode='reflect')-gaussian_filter(z,3.,mode='reflect')))

def corr(x,y,rows=False):
    k=1 if rows else None
    u=x-x.mean(axis=k,keepdims=True)
    v=y-y.mean(axis=k,keepdims=True)
    r=(u*v).sum(axis=k)
    den=np.sqrt((u*u).sum(axis=k)*(v*v).sum(axis=k))
    c=np.divide(r,den,where=den>0,out=np.zeros_like(r))
    return c if rows else float(c)

def variants(y):
    for mirror in (False,True):
        a=y[:,:,::-1] if mirror else y
        for turn in range(4):
            yield mirror,turn,np.rot90(a,turn,axes=(1,2))

def score(x,y):
    xx=x[1].ravel()
    choices=list(variants(y))
    fits=[corr(xx[TRAIN],v[1].ravel()[TRAIN]) for _,_,v in choices]
    ix=int(np.argmax(fits))
    flip,turn,z=choices[ix]
    tests=[corr(xx[TEST],v[1].ravel()[TEST]) for _,_,v in choices]
    displaced=[corr(xx[TEST],np.roll(z[1],s,axis=ax).ravel()[TEST]) for s in (-24,24) for ax in (0,1)]
    best=max(displaced+tests[:ix]+tests[ix+1:])
    raw=corr(x[0].ravel()[TEST],z[0].ravel()[TEST])
    agreements=corr(xx[TEST],z[1].ravel()[TEST],True)
    count=int(np.count_nonzero(agreements>.20))
    ok=(raw>=.75 and tests[ix]>=.4 and count>=20 and tests[ix]-best>=.15)
    return dict(flip=flip,turns_ccw=turn,train=fits[ix],held=tests[ix],raw=raw,cells=count,
                best_control=best,passing=ok,orientations=tests,displacements=displaced)

def run(source,file):
    assert len(P['bounds_xyxy_exclusive'])==29 and hashlib.sha256(source.read_bytes()).hexdigest()==P['sha256']
    with pdf.open(source) as d:
        p={int(n):maps(d,int(n)) for n in P['bounds_xyxy_exclusive']}
    rows=[dict(first=a,second=b,**score(p[a],p[b])) for a,b in itertools.combinations(sorted(p),2)]
    assert len(rows)==406
    ctrl=[next(x['passing'] for x in rows if (x['first'],x['second'])==j) for j in REF]
    for v in rows:
        if v['passing'] or (v['first'],v['second']) in REF:
            print(v['first'],v['second'],v['flip'],v['turns_ccw'],[round(v[n],3) for n in ('raw','held','best_control')],v['cells'],v['passing'])
    print('controls',ctrl,'passes',sum(x['passing'] for x in rows))
    file.write_text(json.dumps(dict(source=P['sha256'],plan=hashlib.sha256(PLAN.read_bytes()).hexdigest(),
                 control=ctrl,enabled=all(ctrl),rows=rows),indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    ap.add_argument('file',type=Path)
    run(**vars(ap.parse_args()))

