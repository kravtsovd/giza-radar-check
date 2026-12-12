"""Small temporal products for exact testing of thousands of templates."""
from response import *
import argparse, time

def build(work,name):
    # sum over pixels once. The template still changes for every imposed phase.
    t,S,R=series(work,name)
    blocks={}
    for label,x,y in [('SS',S,S),('SR',S,R),('RR',R,R)]:
        val=np.zeros((len(t),len(t)),complex)
        for z in range(0,x.shape[1],1024):
            j=slice(z,z+1024)
            val+=np.ascontiguousarray(x[:,j]).dot(np.ascontiguousarray(y[:,j].T.conj()))
        blocks[label]=val
    file=work/(name+'_gram.npz')
    np.savez(file,**blocks)
    maxerr=0.
    for peak,hz in ((60.,2.3),(150.,2.60)):
        d=(wave(t,hz,peak)-1)[:,::7]
        for k,ex in [('move',R),('whole',S)]:
            measured=direct(S,ex,d)
            result=numerator(blocks,d,k=='whole')
            maxerr=max(maxerr,float(abs(scale(measured)-scale(result)).max()),
                       float(abs(result[1]/measured[1]-1).max()))
    assert maxerr<1e-10
    return dict(digest=sha(file),max_error=maxerr)

def numerator(z,d,whole=False):
    B=z['SS'] if whole else z['SR']
    H=z['SS'] if whole else z['RR']
    baseline=z['SS'].sum(axis=1,keepdims=True)
    partner=B.sum(axis=0).conj()[:,None]
    w=d.conj()
    first=baseline+B.dot(w)
    second=partner+(first-baseline if whole else H.dot(w))
    response=first+d*second
    energy=response.sum(axis=0)
    assert np.max(abs(energy.imag/energy.real))<2e-10
    return response,energy.real

def load_products(work):
    manifest=read(work/'products.json')
    if manifest['code']!=sha(Path(__file__)) or manifest['source']!=sha(work/'tile.json'):
        raise ValueError('Regenerate products')
    out={}
    for k in NAMES:
        path=work/(k+'_gram.npz')
        assert sha(path)==manifest['banks'][k]['digest']
        with np.load(path,allow_pickle=False) as z:
            out[k]={label:z[label] for label in z.files}
    with np.load(work/'N1.npz',allow_pickle=False) as z:t=z['time']
    return t,out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--work',type=Path,required=True)
    work=p.parse_args().work
    prev=read(HERE/'validate.json')
    assert prev['accepted'] and prev['tile']==sha(work/'tile.json')
    banks={}
    start=time.monotonic()
    for k in NAMES:
        banks[k]=build(work,k)
        print(k,round(time.monotonic()-start,1),banks[k],flush=True)
    save(work/'products.json',dict(code=sha(Path(__file__)),source=sha(work/'tile.json'),banks=banks))

