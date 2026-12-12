"""Read the crossing points of a proposed set of three vertical sections.

See sphinx_cross_plan.json. Only the three map positions and the independently
fixed image rectangles enter the primary evaluation.
"""
from pathlib import Path
import json
import hashlib
import itertools
from argparse import ArgumentParser
from PIL import Image
import numpy as np
ROOT=Path(__file__).resolve().parent
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
P=ROOT/'sphinx_cross_plan.json'
if digest(P)!='d31a2299164d633239095545e92c3b3f247fd5887acce60ad19a37175b3acc45':
    raise ValueError('crossing plan differs')
plan=json.loads(P.read_bytes())
for f,h in plan['files'].items():
    if digest(ROOT/f)!=h:raise ValueError(f)
cfg=json.loads((ROOT/'sphinx_plan.json').read_text())
lines=json.loads((ROOT/'sphinx_lines.json').read_text())
ids=['25','28','33']
edges=[(0,1),(0,2),(1,2)]
directions=list(itertools.product((0,1),repeat=3))
offset=np.arange(-3,4)*.06
placements=np.array(list(itertools.product(range(7),repeat=3)))
mid=int(np.where(np.all(placements==3,axis=1))[0][0])
assert len(placements)==343
def array(folder,key):
    n,*box=cfg['boxes'][key]
    path=folder/f'{n}.jpg'
    if digest(path)!=cfg['pictures'][path.name]['sha256']:raise ValueError(path.name)
    with Image.open(path) as img:
        return np.asarray(img.convert('RGB').crop(box).resize((401,401),Image.Resampling.BOX),float)[20:381]/255.
def profiles(img,fraction,width,subtract):
    if subtract:img=img-img[:,20:381].mean(1,keepdims=True)
    pos=fraction+offset
    x=np.stack([pos,1-pos])*400
    x=x[:,:,None]+np.arange(width)-(width-1)/2
    i=np.floor(x).astype(int)
    if np.min(i)<0 or np.max(i)>=400:raise ValueError('outside panel')
    d=(x-i)[None,...,None]
    y=((1.-d)*img[:,i]+d*img[:,i+1]).mean(-2)
    y-=y.mean(0,keepdims=True)
    y=y.transpose(1,2,0,3)
    scale=np.sqrt((y*y).sum((-2,-1),keepdims=True))
    assert np.min(scale)>0
    y=y/scale
    assert np.max(np.abs(np.sum(y*y,axis=(-2,-1))-1))<1.e-11
    return y
def evaluate(imgs,names,width,subtract,swap_y=False):
    # one sign per stroke controls both its crossings. Every competing map receives the same sign choices.
    table=[]
    for i,j in edges:
        f=lines['crossings'][ids[i]+'-'+ids[j]]['segment_fractions']
        a,b=[profiles(imgs[names[r]],f[ids[r]],width,subtract) for r in [i,j]]
        u=a.reshape(14,-1)
        table.append(np.stack([np.einsum('ij,kj->ik',u,B.reshape(14,-1),optimize=False) for B in (b,b[:,:,::-1,:])]).reshape(2,2,7,2,7))
    assert np.isfinite(table).all() and np.max(np.abs(table))<=1.+1.e-11
    choices=[]
    for sx in directions:
        for sy in (directions[:4] if swap_y else [(0,0,0)]):
            scores=np.stack([t[sy[i]^sy[j],sx[i],placements[:,i],sx[j],placements[:,j]] for t,(i,j) in zip(table,edges)],1)
            choices.append((sx,sy,scores,scores.min(1)))
    best=max(choices,key=lambda e:e[3][mid])
    best_grid=np.max([q[3] for q in choices],0)
    count=int(np.sum(best_grid>=best_grid[mid]-1.e-12)-1)
    assert count>=0 and best[3][mid]==best_grid[mid]
    return dict(keys=list(names),width=width,row_mean_removed=subtract,free_vertical=swap_y,flip_x=best[0],flip_y=best[1],crossings=best[2][mid].tolist(),minimum=float(best_grid[mid]),rivals_tied_or_above=count,maximum_anywhere=float(np.max(best_grid)),q50=float(np.median(np.delete(best_grid,mid))),passed=bool(best_grid[mid]>=.80 and count<=17),
        choices=[dict(x=a,y=b,scores=c[mid].tolist()) for a,b,c,d in choices] if not swap_y else [])
def main():
    ap=ArgumentParser(description=__doc__);ap.add_argument('images',type=Path);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    main=tuple(plan['pairing'][i] for i in ids)
    side=('A78','C78','B78')
    data={n:array(args.images,n) for n in main+side}
    base=evaluate(data,main,5,True)
    alt=[evaluate(data,g,w,s) for g in (main,side) for w in (1,5,11) for s in (True,False)]
    names=[x for group in (main,side) for x in itertools.permutations(group)]
    trials=[evaluate(data,q,5,True,swap) for q in names for swap in [False,True]]
    result=dict(code=digest(Path(__file__)),plan=digest(P),maps=ids,pair_order=['25-28','25-33','28-33'],width_unit='columns of the 401 by 401 raster',
        primary=base,controls=342,offsets=offset.tolist(),sensitivity=alt,other_assignments=trials,
        largest_minimum=max(trials,key=lambda t:t['minimum']),scope='Tests the pictured color sections on fixed extents. Unknown cropping or different signal processing can break a common profile. Counts of displaced sections are not significance levels.')
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for r in [base,*[a for a in alt if a['width']==5],result['largest_minimum']]:
        print(r['keys'],r['row_mean_removed'],r['flip_x'],r['flip_y'],np.round(r['crossings'],5),r['rivals_tied_or_above'],r['passed'])
if __name__=='__main__':main()


