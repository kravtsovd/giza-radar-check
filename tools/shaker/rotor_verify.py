"""Independent scoring from the two saved arrays using explicit projections.
No gate changes. Also show how well displaced centers fit without a location gate.
See github.com/kravtsovd/giza-radar-check/issues/30 for choices.
"""
# using demeaned vectors on BOTH sides is essential over fractional periods.
from pathlib import Path
import numpy as np
import hashlib,json,sys
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def check(root):
    p=root/'rotor_result.json'
    ref=read(p)
    manifest=read(root/'rotor_process.json')
    assert digest(root/'rotor_process.json')==ref['setup_sha256']
    def arr(name):
        q=root/('rotor_'+name+'.npy')
        assert digest(q)==manifest[name+'_sha256']
        return np.load(q,allow_pickle=False)
    ts,u=arr('time'),arr('moments')
    assert u.shape==(1952,8,5,13,2) and len(ts)==1952
    details={}
    for n,(name,h) in enumerate([('primary',3),('diagnostic',6)]):
        # Interleave the two signs to allow a symmetric comparison at every control.
        rpm=np.arange(96,295)/20.
        z=np.exp(1j*np.pi*h/30*np.outer(ts,np.tile(rpm,2)*np.repeat([1,-1],len(rpm))))
        comp=[]
        for k in range(2):
            s=slice(976*k,976*(k+1))
            y=z[s].copy()
            x=np.array(u[s,:,:,:,n],dtype=np.complex128).reshape(976,-1)
            x-=x.mean(axis=0)
            y-=y.mean(axis=0)
            r=(np.einsum('ij,ik->jk',y.conj(),x,optimize=False))/np.sqrt(np.outer(np.sum(abs(y)**2,axis=0),np.sum(abs(x)**2,axis=0)))
            assert np.isfinite(r).all() and abs(r).max()<=1+1.e-9
            comp.append(r.reshape(2,len(rpm),8,5,13))
        result=[]
        diff=0.
        train=np.zeros((8,5,2))
        second=np.zeros_like(train)
        gate=np.zeros((8,5),dtype=bool)
        for b in range(8):
            o=ref[name]['rows'][b]
            us=[o['target']]+o['controls']
            line=[]
            for c in range(5):
                pair=[]
                for j in range(2):
                    sub=comp[0][j,:,b,c,:]
                    i,g=np.unravel_index(abs(sub).argmax(),sub.shape)
                    val=sub[i,g]
                    pred=comp[1][j,i,b,c,g]*np.conj(val)/abs(val)
                    train[b,c,j]=abs(val)
                    second[b,c,j]=pred.real
                    test=dict(rpm=float(rpm[i]),delta_m=int(g*2-12),train=float(abs(val)),test=float(pred.real),
                              phase_error_deg=float(np.angle(pred,deg=True)))
                    pair.append(test)
                    if j==0 or c==0:
                        v=o['reverse'] if j else us[c]
                        diff=max(diff,max(abs(test[a]-v[a]) for a in test))
                ok=pair[0]['train']>=.20 and pair[0]['test']>=.15 and abs(pair[0]['phase_error_deg'])<=45
                gate[b,c]=ok and pair[0]['test']>pair[1]['test']
                line.append(dict(positive=pair[0],negative=pair[1],except_location=bool(gate[b,c])))
            result.append(line)
        winners=np.argmax(second[:,:,0],axis=1)
        best=(np.arange(5)==winners[:,None])&gate
        assert diff<1.e-7
        assert np.array_equal(best[:,0],np.array([r['passed'] for r in ref[name]['rows']]))
        details[name]=dict(max_score_error=diff,rows_verified=8*6,strict_winners_by_position=best.sum(axis=0).tolist(),
            except_location=gate.sum(axis=0).tolist(),positive_beats_reverse_in_fit=(train[:,:,0]>train[:,:,1]).sum(axis=0).tolist(),
            beats_reverse_held=(second[:,:,0]>second[:,:,1]).sum(axis=0).tolist(),
            mean_test_by_position=second[:,:,0].mean(axis=0).tolist(),rows=result)
        print(name,{k:v for k,v in details[name].items() if k!='rows'})
    (root/'rotor_verify.json').write_text(json.dumps(dict(source=digest(p),center_order_m=[0,-160,-80,80,160],**details),indent=1,allow_nan=False)+'\n')
if __name__=='__main__':check(Path(sys.argv[1]))

