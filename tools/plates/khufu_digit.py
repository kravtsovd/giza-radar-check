"""Check a disputed digit on the original dimension graphic.
See https://github.com/kravtsovd/giza-radar-check/issues/29#issuecomment-7676297007. Subpixel registration is of the printed font only.
"""
# keep the two obscured digit readings separate from the locked original comparison.
from pathlib import Path
from argparse import ArgumentParser
from PIL import Image
from scipy.ndimage import map_coordinates
import numpy as np
import hashlib,json
HERE=Path(__file__).resolve().parent
PLAN=HERE/'khufu_digit_plan.json'
assert hashlib.sha256(PLAN.read_bytes()).hexdigest()=='e29921824a971170ca5574a8a685ed87e4f3c2021f72685c975aae0da2f4188f'
P=json.loads(PLAN.read_bytes())
def score(img,center,wide,trim,omit=-1):
    x,y=center
    yy,xx=np.mgrid[-5:6,-5:6]
    ok=((xx<(-4 if wide else -3))|(xx>(-1 if wide else -2)))&(yy<=(3 if trim else 5))
    tx,ty=xx[ok],yy[ok]
    v=img[y+ty,x+tx]
    v=(v-v.mean())/np.linalg.norm(v-v.mean())
    dy,dx=np.mgrid[-10:11,-10:11]/5
    examples=[]
    for j,(digit,xo,yo) in enumerate(P['centers']):
        if j==omit:continue
        z=map_coordinates(img,[ty+yo+dy[:,:,None],tx+xo+dx[:,:,None]],order=1,mode='nearest')
        z-=z.mean(axis=2,keepdims=True)
        r=np.sum(z*v,axis=2)/np.linalg.norm(z,axis=2)
        k=np.unravel_index(np.argmax(r),r.shape)
        examples.append(dict(template=j,digit=digit,r=float(r[k]),offset=[float(dx[k]),float(dy[k])]))
    best,mid={},{}
    for d in [3,8]:
        vals=[v['r'] for v in examples if v['digit']==d]
        best[d]=max(vals)
        mid[d]=float(np.median(vals))
    return dict(examples=examples,best=best,medians=mid,strongest=max(best,key=best.get),median=max(mid,key=mid.get),
                gap=abs(best[3]-best[8]),n=len(v))

def check(img,wide,trim):
    q=score(img,P['target'],wide,trim)
    tests=[score(img,[x,y],wide,trim,j) for j,(n,x,y) in enumerate(P['centers'])]
    hits=sum(t['strongest']==c[0] for t,c in zip(tests,P['centers']))
    ok=hits>=4 and q['strongest']==q['median'] and q['gap']>=.05
    return dict(target=q,checks=tests,correct=hits,qualified=ok,choice=q['strongest'] if ok else None)

def run(source,out):
    assert hashlib.sha256(source.read_bytes()).hexdigest()==P['sha256']
    img=np.array(Image.open(source).convert('RGB')).mean(axis=2)
    result=dict(plan=hashlib.sha256(PLAN.read_bytes()).hexdigest(),source=P['sha256'],checks={},interpretations={})
    for tag,wide,trim in [('primary',False,False),('wide',True,False),('trimmed',False,True)]:
        r=check(img,wide,trim)
        result['checks'][tag]=r
        print(tag,r['target']['best'],r['target']['medians'],r['correct'],r['choice'])
    prior=json.loads((HERE/'khufu_read.json').read_bytes())
    for length in (126.036,126.086):
        table={}
        for name,model in prior['models'].items():
            a=next(k for k in model['read'] if k['paper_m']==126.086)
            e=abs(length-a['movie_m'])
            same=e<=max(3.,.1*length)
            table[name]=dict(movie=a['movie_m'],abs_error=e,percent=100*e/length,within=same,
                             agreement=model['agree']+int(same)-int(a['agrees']))
        result['interpretations'][str(length)]=dict(max_height_m=146.6*(1.-length/230.4),models=table)
    out.write_text(json.dumps(result,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    run(**vars(p.parse_args()))
