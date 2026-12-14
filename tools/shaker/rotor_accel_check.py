"""Audit acceleration and phase scores without the optimizer, then inspect selected rows.
Uses the local dechirped envelopes, time vectors, and picks from issue 30.
"""
# evaluate the winning phase and its zero-acceleration rival directly, including rejected rows.
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
import json
import rotor as r
import rotor_profiles as rc
from rotor_accel import K,load

def run(folder,batch,proof):
    m=json.loads((proof/'rotor_accel_info.json').read_bytes())
    desc=json.loads((proof/'rotor_accel_result.json').read_bytes())
    assert desc['setup']==r.sha(proof/'rotor_accel_info.json')
    assert m['sha256']==r.sha(batch/'rotor_accel.npy')
    rows=np.load(batch/'rotor_accel.npy',allow_pickle=False)
    y=rc.strips(batch)
    p,t,d=load(folder)
    worst=[0.,0.]
    scores=[]
    ceilings=[]
    for i,block in enumerate(rows):
        a=block.reshape(8,24,9)
        clock=t[i,128:896]-t[i,511:513].mean()
        z=a[:,:,0,None]+a[:,:,1,None]*clock
        point=z/rc.STEP_M+rc.N
        k=np.floor(point).astype(int)
        fraction=point-k
        phase=np.zeros_like(z,dtype='c16')
        for j in range(-3,5):
            w=np.ones_like(fraction)
            for j2 in range(-3,5):
                if j2!=j:w*=(fraction-j2)/(j-j2)
            phase+=y[i*8+np.arange(1,7).repeat(128),np.arange(8)[:,None,None],np.tile(np.arange(128),6),k+j]*w
        energy=(abs(phase)**2).mean(axis=2)
        pair=[]
        for j,(vel,acc) in enumerate([(a[:,:,4],a[:,:,5]),(a[:,:,8],np.zeros_like(a[:,:,8]))]):
            pred=np.exp(1j*K*(vel[:,:,None]*clock+.5*acc[:,:,None]*clock**2))
            c=abs((phase*pred).mean(axis=2))**2/energy
            worst[j]=max(worst[j],float(abs(c-a[:,:,6+j]).max()))
            pair.append(c)
        scores.append(np.stack(pair,-1).reshape(8,3,2,4,2))
        assert np.all(np.abs(a[:,:,1]-a[:,:,4])<=2.000001)
        ceilings.append([float(energy.min()),float(energy.max())])
    scores=np.stack(scores)
    assert np.isfinite(scores).all() and max(worst)<1.e-5
    accept=(scores[...,0]>=.45)&(scores[...,0]-scores[...,1]>=.2)&(abs(rows[...,5])>=12)&(abs(rows[...,5])<120)
    sign=np.sign(-rows[...,3]*rows[...,5]).astype('i')
    flags=sign*accept.astype('i')
    voted=np.sign(flags.sum(axis=(3,4))).reshape(2,122,8,3).sum(axis=1)
    matched=0
    for i,row in enumerate(desc['rows']):
        for j,u in enumerate(row['positions']):
            assert u['scores']==voted[:,i,j].tolist()
            matched+=len(u['scores'])
    assert int(accept.sum())==desc['retained']
    rec=[]
    for j,c in enumerate([0,-100,100]):
        part=rows[:,:,j].reshape(-1,9)
        delta=part[:,6]-part[:,7]
        rec.append(dict(range_m=c,n=len(part),selected=int(accept[:,:,j].sum()),inward=int((flags[:,:,j]>0).sum()),outward=int((flags[:,:,j]<0).sum()),
            within_one_step_of_fixed=int((abs(part[:,5])<=4).sum()),zero_acceleration=int((part[:,5]==0).sum()),
            over_coherence=int((part[:,6]>=.45).sum()),over_gain=int((delta>=.20).sum()),both=int(((part[:,6]>=.45)&(delta>=.2)).sum()),
            median_gain=float(np.median(delta)),median_constant_score=float(np.median(part[:,7])),
            accepted_acceleration_counts={str(int(a)):int(cnt) for a,cnt in zip(*np.unique(part[accept[:,:,j].ravel(),5],return_counts=True))}))
    ev=[]
    for pos in np.argwhere(accept):
        n,h,j,s,pick=pos
        z=rows[tuple(pos)]
        ev.append(dict(index=pos.tolist(),relative_s=float(t[n,511:513].mean()),name=r.BASES[h]['label'],origin_m=[0,-100,100][j],
                       inward=bool(sign[tuple(pos)]==1),x_m=float(z[3]),speed_m_s=float(z[4]),
                       a_m_s2=float(z[5]),coherent_fraction=float(z[6]),constant_fraction=float(z[7])))
    out=dict(source=r.sha(proof/'rotor_accel_result.json'),checked_coherences=int(scores.size),max_error=worst,
             verified_half_scores=matched,centers=rec,events=ev)
    r.save(proof/'rotor_accel_check.json',out)
    print(worst,matched)
    for q in rec:print(q)
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for name in ['folder','batch','proof']:p.add_argument(name,type=Path)
    o=p.parse_args()
    run(o.folder,o.batch,o.proof)

