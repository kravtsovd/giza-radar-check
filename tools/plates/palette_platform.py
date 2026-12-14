"""Cross-platform check. Prepare numeric inputs beside palette_versions.py.
Run only 'check' on a second machine with NumPy and SciPy. Keep the image arrays local.
Uses https://www.accadradinuovo.com/Lab/giza_sar_verifica_en.html#confronto and the journal in khufu_plan.json.
"""
# Strip away image decoders and repeat just the nearest-neighbor lookup.
import hashlib,json,platform,sys
import numpy as np


def sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def prepare(dst,package,pdf):
    from pathlib import Path
    from palette_versions import read, panels, palette
    rect,_,table=read(Path(package))
    im=panels(Path(pdf))
    data={'raw':np.median(im[24][179:1084,2606:2633],axis=1)[::-1].copy(),'pad':palette(im)}
    for k,field in table.items():
        a,b,c,d=rect[str(k)]
        pixels=im[k][b:d,a:c]
        cols,inv=np.unique(pixels.reshape(-1,3),axis=0,return_inverse=True)
        data['col'+str(k)]=cols
        data['inv'+str(k)]=inv.reshape(pixels.shape[:2]).astype('<i4')
        data['ref'+str(k)]=field['v'].astype('<f4')
        data['use'+str(k)]=field['valido']
        data['d'+str(k)]=field['d'].astype('<f4')
    np.savez(dst,**data)


def check(src,order=None):
    import scipy
    from scipy.spatial import cKDTree
    out={'system':platform.system(),'arch':platform.machine(),'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'orders':{},'figures':{}}
    with np.load(src,allow_pickle=False) as data:
        for key in ('pad','raw'):
            lut=data[key]
            tree=cKDTree(lut)
            perm=tree.indices.astype('<i4')
            if order:
                with open(order+'-'+key+'.txt','w') as f:
                    for r,g,b in lut:
                        print(int(r),int(g),int(b),file=f)
                np.savetxt(order+'-'+key+'.ix',perm,fmt='%d')
            out['orders'][key]=dict(palette=sha(lut.astype('<i4')),tree_indices=sha(perm),nodes=tree.size)
            for k in (['24'] if key=='pad' else ['25','26','27']):
                cols,inv,ref,use,dist=[data[name+k] for name in ('col','inv','ref','use','d')]
                d,i=tree.query(cols,workers=1)
                v=(i[inv]/(len(lut)-1)).astype('<f4')
                assert np.array_equal(d[inv].astype('<f4'),dist)
                out['figures'][k]=dict(decoded=sha(v),saved=sha(ref),all=int((ref!=v).sum()),valid=int(((ref!=v)&use).sum()),cost_equal=True)
    print(json.dumps(out,indent=1))


if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare(*sys.argv[2:])
    elif sys.argv[1]=='check':check(*sys.argv[2:])
    else:raise SystemExit('prepare DATA.npz PACKAGE.zip JOURNAL.pdf | check DATA.npz [ORDER_PREFIX]')

