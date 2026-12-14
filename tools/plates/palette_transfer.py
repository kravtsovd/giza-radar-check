"""Test two fixed leaf orders on the same colors. See palette_platform.py for the source fields.
python palette_transfer.py DATA.npz [permutations.json]
"""
# Only permute the rows of a searched leaf. Never modify a tree or choose a winner per pixel.
from pathlib import Path
import json,sys
import numpy as np
from scipy.spatial import cKDTree
from palette_platform import sha


def order(tree,lut,indices):
    perm=np.asarray(indices,dtype='<i4')
    assert np.array_equal(np.sort(perm),np.arange(len(lut)))
    leaves=[]
    def visit(node):
        if node.split_dim>=0:
            visit(node.lesser)
            visit(node.greater)
        else:
            a,b=node.start_idx,node.end_idx
            candidate=perm[a:b]
            assert sorted(candidate)==sorted(tree.indices[a:b])
            leaves.append(candidate)
    visit(tree.tree)
    return leaves,sha(perm)


def vote(leaves,lut,cols,winner):
    # Membership of the first minimum-cost leaf is determined by the native lookup.
    # Within that leaf use only squared integer RGB distances, ties to first position.
    start=np.zeros(len(lut),dtype=int)
    for j,group in enumerate(leaves):start[group]=j
    members=start[winner]
    pick=np.full(winner.shape,-1)
    for n,group in enumerate(leaves):
        where=np.flatnonzero(members==n)
        c=cols[where].astype('i')
        rows=lut[group].astype('i')
        cost=(c**2).sum(1)[:,None]+(rows**2).sum(1)-2*(c@rows.T)
        pick[where]=group[cost.argmin(1)]
    assert (pick>=0).all()
    return pick


def transfer(source,orders):
    out={}
    with np.load(source,allow_pickle=False) as data:
        for key,figs in [('pad',['24']),('raw',['25','26','27'])]:
            lut=data[key]
            tree=cKDTree(lut)
            plans={tag:order(tree,lut,v[key]) for tag,v in orders.items()}
            for k in figs:
                cols,inv,ref,use,dist=[data[name+k] for name in ('col','inv','ref','use','d')]
                d,i=tree.query(cols,workers=1)
                assert np.array_equal(d[inv].astype('<f4'),dist)
                record=dict(nrgb=len(cols),all=int(ref.size),used=int(use.sum()),palette=key,ref=sha(ref),leaves=len(plans['gcc'][0]))
                for tag,(leaves,ix) in plans.items():
                    j=vote(leaves,lut,cols,i)
                    assert np.array_equal(np.linalg.norm(cols-lut[j],axis=1),d)
                    v=(j[inv]/(len(lut)-1)).astype('<f4')
                    record[tag]=dict(order=ix,values=sha(v),unequal_all=int((ref!=v).sum()),unequal_valid=int(((ref!=v)&use).sum()))
                    if ix==sha(tree.indices.astype('<i4')):assert np.array_equal(j,i)
                out[k]=record
    return out


if __name__=='__main__':
    src=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).with_name('palette_orders.json')
    print(json.dumps(transfer(sys.argv[1],json.loads(src.read_text())),indent=1))

