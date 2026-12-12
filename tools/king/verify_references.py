"""Check every saved rank by the matrix inversion lemma on 32 reference traces.

Uses just NumPy and the archived trace packets. No production score functions.
"""
# avoid repeating the 192-dimensional Cholesky implementation in the audit.
import sys, json, hashlib
from pathlib import Path
import numpy as np

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def evaluate(y,a,sub,cov):
    def center(x):return x-x.mean(axis=0)
    def common(X):return np.median(X.real,axis=1)+1j*np.median(X.imag,axis=1)
    obs=y if sub is None else y-common(sub)
    z=np.column_stack((center(a),center(obs)))
    cross=lambda left,right:np.einsum('ti,tj->ij',left.conj(),right)
    gram=cross(z,z)
    if cov is not None:
        x=center(cov-common(cov)[:,None])
        mu=np.vdot(x,x).real/(3*len(x))
        tmp=cross(x,z)
        gram-=cross(tmp,np.linalg.solve(cross(x,x)+mu*np.eye(x.shape[1]),tmp))
    score=abs(gram[0,1])**2/(gram[0,0].real*gram[1,1].real)
    return score,np.linalg.norm(obs)/np.sqrt(len(obs))

def run(folder):
    file=folder/'references_result.json'
    result=json.loads(file.read_text())
    seen=set()
    count=0
    peak=0
    for day,entries in result['geometry'].items():
        for label,record in entries.items():
            fp=folder/record['file']
            assert digest(fp)==record['sha256']
            with np.load(fp,allow_pickle=False) as z:
                s=z['track']
                k=z['k']
                power=z['power'][:33]
                base=s[:,33:65]
                full=record['kind']!='old_base'
                if full:
                    en=z['en']
                    rc=np.floor(z['rc'])
                    delta=en[65:].reshape(33,32,2)-en[:33,None]
                    assert np.max(abs(np.linalg.norm(delta,axis=2)-48))<1e-10
                    assert np.max(abs(delta-delta[0]))<1e-10
                    assert np.min(np.linalg.norm(rc[65:].reshape(33,32,2)-rc[:33,None],axis=2))>0
                for target,h in record['targets'].items():
                    scored={}
                    for i in range(33):
                        opts={'base' if full else 'old_base':(base,base)}
                        if full:
                            gc=s[:,65:97]
                            gi=s[:,65+i*32:97+i*32]
                            opts.update(center_of_target=(gc,gc),individual=(gi,gi),
                                 base_subtract_local_cov=(base,gi),local_subtract_base_cov=(gi,base),raw=(None,None))
                        for key,(sub,cov) in opts.items():
                            f,r=evaluate(s[:,i],np.exp(1j*k[:,i]*h),sub,cov)
                            scored.setdefault(key,[]).append([f,r,power[i]])
                    for key,values in scored.items():
                        expected=result['scores'][target][day][key]
                        seen.add((target,day,key))
                        ranks=[]
                        for name,p in zip(('focus','rms','power'),np.array(values).T):
                            delta=np.abs(p-np.array(expected[name]['positions']))
                            np.testing.assert_allclose(p,expected[name]['positions'],rtol=2.e-9,atol=1e-14)
                            peak=max(peak,float(delta.max()))
                            count+=len(p)
                            ranks.append(int(np.sum(p[1:]<p[0])))
                            assert ranks[-1]==expected[name]['beaten']
                        assert bool(ranks[0]>=31 and ranks[0]>max(ranks[1:]))==expected['gate']
                        if key!='old_base':
                            main=result['verdicts'][target][key]
                            assert main['ranks'][day]==[ranks[0],ranks[2],ranks[1]]
    assert seen=={(t,d,k) for t,curves in result['scores'].items() for d,reg in curves.items() for k in reg}
    for t,rows in result['verdicts'].items():
        for k,v in rows.items():
            flags=[result['scores'][t][day][k]['gate'] for day in ('20240916','20241004','20250602')]
            assert flags[0]==v['selection'] and all(flags[1:])==v['transfer']
    out=dict(evidence=digest(file),audit=digest(Path(__file__)),groups=len(seen),values=count,max_absolute_error=peak)
    (folder/'reference_check.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)

if __name__=='__main__':run(Path(sys.argv[1]))
