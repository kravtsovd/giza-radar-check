"""Test whether half of each image predicts the other half's display adjustment.
https://github.com/kravtsovd/giza-radar-check/issues/10#issuecomment-7689289308
Known full-image fits. This is a diagnostic, not new independent input.
"""
import json,argparse
import numpy as np
from pathlib import Path
import sphinx_transfer as st
import sphinx_editions as se
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/10#issuecomment-7689289308'

def score(a):
    src=json.loads(se.S.read_bytes())
    it,im=se.read(a.italian,src['it'])
    en,em=se.read(a.english,src['en'])
    assert it['original_bytes'] and en['original_bytes']
    pairs=[(x,y)for x in im for y in em]
    labels=[(i,j) for i in src['labels'] for j in src['labels']]
    for edition,l in (('Italian',im),('English',em)):
        for i,j in ((0,2),(2,0)):
            pairs.append((l[i],l[j][:,::-1].copy()))
            labels.append((edition+' '+src['labels'][i],edition+' '+src['labels'][j]+' mirrored'))
    U,V=[np.asarray(p,dtype=float)for p in zip(*pairs)]
    A,B=[np.array([st.angles(x)for x in p]) for p in zip(*pairs)]
    # data select the transform only on one half. The common allowed set depends on coordinates, not scores.
    grids=[]
    backup=st.X
    try:
        for lo in (6,54):
            st.X=np.arange(lo,lo+36)
            grids.append(st.sweep(U,V))
    finally:st.X=backup
    common=sorted(set(grids[0]) & set(grids[1]))
    directions=[]
    for side,name in ((0,'left'),(1,'right')):
        train,test=grids[side],grids[1-side]
        winners=np.argmax(np.stack([train[k][0]for k in common]),axis=0)
        table=[]
        def final(q,c,d,M,N):
            p,v=st.apply(c,d,M[q:q+1],N[q:q+1])
            return float(st.corr(p,v)[0,0])
        for q,index in enumerate(winners):
            k=common[index]
            fit,c1,d1=train[k];held,c,d=test[k]
            val=final(q,c,d,U,V)
            edge=final(q,c,d,A,B)
            np.testing.assert_allclose([val,final(q,c1,d1,U,V)],[held[q],fit[q]],rtol=0,atol=1e-10)
            n=len(c[2])*len(d[2])
            table.append(dict(images=labels[q],mapping=st.coords(k),coverage=n/(36*36),training=float(fit[q]),
                         color=val,gradient=edge,above_both=val>.9 and edge>.65))
        matches=[]
        for i in range(4):
            q=i*5
            other=max(table[4*i+j]['color']for j in range(4) if j!=i)
            p=table[q]
            matches.append(dict(position=src['labels'][i],details=p,lead=p['color']-other,pass_held=p['above_both'] and p['color']>other))
        directions.append(dict(training_half=name,comparisons=table[:16],mirror=table[16:],paired=matches,
               passing=sum(p['pass_held']for p in matches)))
    return dict(method=PLAN,inputs=[it,en],eligible=len(common),directions=directions,
       note='Views and splits reuse the same images. Left/right as labeled. Reverse directions on mirrors provide no additional replication.')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('italian','english','out'):parser.add_argument('--'+k,type=Path,required=True)
    a=parser.parse_args()
    r=score(a)
    a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    for row in r['directions']:
        print(row['training_half'],row['passing'])
        for m in row['paired']:
            d=m['details']
            print(m['position'],d['mapping'],*(round(x,5)for x in (d['color'],d['gradient'],m['lead'])))
        for m in row['mirror']:
            print(m['images'][0],m['mapping'],round(m['color'],4),round(m['gradient'],4))

