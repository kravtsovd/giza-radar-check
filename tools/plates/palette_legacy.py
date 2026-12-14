"""Replay the original Figure 24 calculations, including the original color ties.
The December 13 replacement for 25 through 27 is in palette_cross.py.
"""
# Reproduce the historical instrument rather than silently adopting native tie order.
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from palette_transfer import order, vote
from palette_platform import sha


def original(lut,img):
    assert (lut==np.rint(lut)).all()
    table=json.loads(Path(__file__).with_name('palette_legacy.json').read_text())
    rows=table[sha(lut.astype('<i4'))]
    tree=cKDTree(lut)
    leaves,_=order(tree,lut,rows)
    colors,inv=np.unique(img.reshape(-1,3),return_inverse=True,axis=0)
    inv=inv.reshape(img.shape[:-1])
    d,i=tree.query(colors,workers=1)
    chosen=vote(leaves,lut,colors,i)
    assert np.array_equal(np.linalg.norm(colors-lut[chosen],axis=1),d)
    return d[inv],chosen[inv]

