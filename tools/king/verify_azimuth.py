"""Recheck azimuth sensitivity by direct solution on the reference covariance spectrum."""
# independent verification keeps DFT registration output fixed, changing the linear algebra.
from pathlib import Path
import json,hashlib,sys
import numpy as np
from scipy.linalg import eigh

def recalc(y,a,power,u,x):
    common=lambda r:np.median(r.real,axis=1)+1j*np.median(r.imag,axis=1)
    center=lambda m:m-m.mean(axis=0,keepdims=True)
    x=center(x-common(x)[:,None])
    obs=y-common(u)[:,None]
    rms=np.linalg.norm(obs,axis=0)/(len(y)**.5)
    d,v=eigh(np.einsum('ir,jr->ij',x,x.conj()),driver='evd')
    weights=(3*d+d.mean())**(-.5)
    norm=lambda q:np.einsum('ki,kj->ij',v.conj(),center(q))*weights[:,None]
    z,b=norm(obs),norm(a)
    y=z/np.linalg.norm(z,axis=0)
    a=b/np.linalg.norm(b,axis=0)
    score=np.abs(np.sum(y*a.conj(),axis=0))**2
    ranks=[int(np.sum(v[0]>v[1:])) for v in (score,power,rms)]
    return ranks,score

def checksum(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def run(folder):
    prooffile=folder/'azimuth_result.json'
    results=json.loads(prooffile.read_text())
    diff=0.
    cases=0
    valid={}
    for d,data in results['dates'].items():
        path=folder/data['receipt']['file']
        assert checksum(path)==data['receipt']['sha256']
        with np.load(path,allow_pickle=False) as z:
            y=z['track'][:,:33]
            ring=z['track'][:,33:]
            pos=z['en'][33:]
            np.testing.assert_allclose(np.linalg.norm(pos,axis=1),48,atol=1.e-10)
            angles=np.unwrap(np.arctan2(pos[:,1],pos[:,0]))
            np.testing.assert_allclose(angles*180/np.pi,np.arange(512)*.703125,atol=2.e-10)
            atom=np.exp(43j*z['k'])
            power=z['power'][:33]
        row=np.arange(512)
        orig=ring[:,row%16==0]
        valid[d]={}
        for key,r in data['rows'].items():
            name,q=key.split('/')
            i=int(q)
            if name.isdecimal():
                ids=(row%(512//int(name)))==i
                u=x=ring[:,ids]
            elif name=='omit':
                u=x=orig[:,np.arange(32)!=i]
            elif name=='median':u,x=ring[:,row%16==i],orig
            elif name=='covariance':u,x=orig,ring[:,row%16==i]
            else:raise ValueError(key)
            scores,v=recalc(y,atom,power,u,x)
            assert scores==[r[k] for k in ('focus','power','rms')]
            assert scores[0]==results['summary'][name]['focus_wins'][d][i]
            passed=scores[0]>max(30,*scores[1:])
            assert passed==r['gate']
            valid[d][key]=passed
            avg=[v[0],np.sort(v[1:])[-2],v[1:].max()]
            diff=max(diff,float(np.max(abs(np.asarray(avg)-[r[k] for k in ('target','runner_up','highest_neighbor')]))))
            cases+=1
    for name,report in results['summary'].items():
        a=lambda days:[i for i in range(report['count']) if all(valid[d][name+'/'+str(i)] for d in days)]
        assert report['both_dates']==a(['20241004','20250602']) and report['all_three']==a(valid)
    assert results['stable']==(len(results['summary']['32']['both_dates'])>=8 and bool(results['summary']['512']['both_dates']))
    assert diff<1.e-10
    final=dict(code=checksum(Path(__file__)),input=checksum(prooffile),groups=cases,ranks=cases*3,max_focus_difference=diff)
    (folder/'azimuth_check.json').write_text(json.dumps(final,indent=1)+'\n')
    print(final)

if __name__=='__main__':run(Path(sys.argv[1]))
