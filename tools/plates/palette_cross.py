"""Cross the edge treatment with within-leaf order. Recheck plots under both settings.
Same numerical sources and pins as palette_versions.py. The old padding is an explicit control.
python palette_cross.py DATA.npz PACKAGE.zip [--strips]
"""
# Keep the 24b correction and the platform order as independent factors.
import sys, json, time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from palette_platform import sha
from palette_transfer import order, vote
from palette_versions import read, path, evaluate, HERE
from enlargements import readback
from collections import Counter


def breakdown(v,m,ax,scale,strips):
    info=readback(v,m,ax,scale,True)
    stats={k:{'row':r['main']['lag'],'mapped':r['main']['mapped'],'second':r['main']['runner_up'],
              'score':r['main']['score'],'gap':r['main']['margin'],'other_window':r['reference']['lag']} for k,r in info.items()}
    if strips:
        trials=[]
        for dim in [0,1]:
            for ids in np.array_split(np.arange(m.shape[dim]),12):
                kept=m.copy()
                if dim:kept[:,ids]=False
                else:kept[ids]=False
                trials.append(readback(v,kept,ax,scale))
                time.sleep(.08)
        for k in info:
            stats[k]['strip_counts']=dict(Counter(q[k] for q in trials))
            stats[k]['strip_lags']=[q[k] for q in trials]
    return stats


def cross(source,package,strips=False):
    _,sizes,tables=read(Path(package))
    orders=json.loads((HERE/'palette_orders.json').read_text())
    results={}
    with np.load(source,allow_pickle=False) as data:
        for key,figs in [('pad',['24','25','26','27']),('raw',['25','26','27'])]:
            lut=data[key]
            tree=cKDTree(lut)
            plans={tag:order(tree,lut,v[key]) for tag,v in orders.items()}
            for k in figs:
                cols,inv,ref,use,dist=[data[name+k] for name in ('col','inv','ref','use','d')]
                assert np.array_equal(ref,tables[int(k)]['v'])
                d,i=tree.query(cols,workers=1)
                sx,sy=(1.,1.) if k=='24' else sizes[k]['x0_y0_sx_sy'][2:]
                if key=='pad' and k!='24':
                    # Derive the mask with all exclusions fixed, except for the RGB distance cut.
                    from paired import binary_dilation
                    y,x=np.indices(inv.shape)
                    m=(x>=5)&(x<inv.shape[1]-5)&(y>=5)&(y<inv.shape[0]-5)&(d[inv]<=30)
                    if k=='27':
                        r,g,b=cols[inv].transpose(2,0,1)
                        mark=((r>200)&(g<90)&(b<100)&(x<640))|((r>200)&(g>200)&(b<60)&(x<640))|((r>220)&(g>220)&(b>220))
                        m&=~binary_dilation(mark,iterations=2)
                else:
                    assert np.array_equal(d[inv].astype('<f4'),dist)
                    m=use
                for tag,(leaves,ix) in plans.items():
                    j=vote(leaves,lut,cols,i)
                    assert np.array_equal(np.linalg.norm(cols-lut[j],axis=1),d)
                    v=(j[inv]/(len(lut)-1)).astype('<f4')
                    matched=key==('pad' if k=='24' else 'raw')
                    lab=matched and tag=='gcc'
                    if lab:assert np.array_equal(v,ref)
                    do_strips=strips and k!='24'
                    r=dict(matches_lab=lab,edge_matches_lab=matched,order=ix,mask=sha(m.astype('u1')),values=sha(v),
                           valid=int(m.sum()),mask_changes=int((m!=use).sum()),
                           vertical=breakdown(v,m,0,sy,do_strips),horizontal=breakdown(v,m,1,sx,do_strips))
                    if k=='26':r['path']=path(v,m,sy)['intervals']
                    if k=='24':r['boxes']=evaluate(v,m)
                    results.setdefault(k,{})[key+'_'+tag]=r
    return results


if __name__=='__main__':
    print(json.dumps(cross(*sys.argv[1:3],strips='--strips' in sys.argv),indent=1,allow_nan=False,default=lambda x:x.tolist()))

