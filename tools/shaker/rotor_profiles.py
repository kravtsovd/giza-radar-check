"""Cache local range envelopes for the eight nominal hubs in issue 30.
Input is the original public phase history checked by rotor_fetch.py.
A local replay needs 20 GB in addition to the original 25.7 GB.
"""
# carry the center phase but leave the carrier off each local range bin so interpolation remains band limited.
from pathlib import Path
import hashlib,time,json
from argparse import ArgumentParser
import numpy as np
import rotor as r
STEP=2
N=608
HEIGHT=2*N+1
STEP_M=r.D*STEP
GRID=STEP*np.arange(-N,N+1)
SHAPE=(r.GROUPS,8,r.BLOCK,HEIGHT)
OFFSET=GRID*r.D
def sample(z,delay,amp):
    n=len(delay)
    u=delay.T/(2*r.D)
    out=np.zeros((8,n,HEIGHT),dtype='c8')
    rows=np.arange(n)[None,:,None]
    for k,w in r.tap_weights(u):
        out+=z[rows,k[:,:,None]+GRID]*w[:,:,None]
    out*=np.complex64(np.exp((2j*np.pi*r.FREF/r.C)*delay.T)*amp[None,:])[:,:,None]
    return out
def update_sha(h,block):
    h.update(memoryview(np.ascontiguousarray(block)).cast('B'))
def cache(folder,out):
    receipt=json.loads((folder/'rotor_receipt.json').read_bytes())
    assert receipt['etag']==r.EXPECTED and receipt['bytes']==r.N
    path=folder/r.URL.split('/')[-1]
    assert path.stat().st_size==r.N
    p,t,dt,d=r.meta(path)
    src=np.memmap(path,mode='r',dtype='>i2',offset=r.FIRST,shape=(r.ROWS,r.COLS,2))
    method=r.sha(Path(__file__))
    state=out/'rotor_cache.json'
    calc=hashlib.sha256()
    out.mkdir(parents=True,exist_ok=True)
    file=out/'rotor_strips.npy'
    cursor=0
    if file.exists() and state.exists():
        doc=json.loads(state.read_bytes())
        assert doc['file']==receipt and doc['program']==method and doc['pulses']==d['code_sha256']
        cursor=doc['completed']
    else:
        doc=dict(file=receipt,program=method,pulses=d['code_sha256'],shape=list(SHAPE),step_m=STEP_M,max_m=OFFSET[-1].item(),
                 completed=0,checks=[])
    x=np.lib.format.open_memmap(file,mode='r+' if cursor else 'w+',dtype='c8',shape=SHAPE)
    assert x.shape==SHAPE
    for i in range(cursor):update_sha(calc,x[i])
    if cursor:assert calc.hexdigest()==doc['array_sha256']
    w=r.range_weights(p)
    xyz=r.positions()
    start=time.time()
    for j in range(cursor,r.GROUPS):
        s=slice(j*r.BLOCK,(j+1)*r.BLOCK)
        m=p[s]
        d=r.paths(m,xyz)
        z=r.range_fft(src[s],w)
        v=sample(z,d,m[:,17])
        if j in [0,669,1338,1951]:
            q=r.dechirp(z,d,m[:,17])
            error=abs(q[:,:,r.GRID.size//2-N//2:r.GRID.size//2+N//2+1]-v[:,:,::2]).max()
            assert error==0.
            doc['checks'].append(dict(group=j,max_difference_same_samples=float(error)))
        del z
        assert np.isfinite(v).all()
        x[j]=v
        update_sha(calc,v)
        if (j+1)%64==0 or j in (cursor,r.GROUPS-1):
            x.flush()
            doc.update(completed=j+1,array_sha256=calc.hexdigest())
            r.save(state,doc)
            print('cached',j+1,r.GROUPS,round(time.time()-start,2),flush=True)
def strips(folder):
    lock=json.loads((folder/'rotor_cache.json').read_bytes())
    assert lock['program']==r.sha(Path(__file__)) and lock['completed']==r.GROUPS
    y=np.load(folder/'rotor_strips.npy',mmap_mode='r',allow_pickle=False)
    assert y.shape==SHAPE and y.dtype=='c8'
    return y
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    o=p.parse_args()
    cache(o.folder,o.output)

