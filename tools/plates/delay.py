"""Test a time axis for the Osiris broadcast. Requires numpy, scipy.
All distances from extension_plan.json. See delay_plan.json for the scope and source.
"""
from pathlib import Path
import itertools
import json
from hashlib import sha256
import numpy as np
from scipy.optimize import linprog

HERE=Path(__file__).resolve().parent
PLAN=HERE/'delay_plan.json'
P=json.loads(PLAN.read_bytes())
A=json.loads((HERE/'extension_plan.json').read_bytes())
S=json.loads((HERE/P['input']).read_bytes())
OBS=S['measured']
ROOM=np.asarray(A['y_landmark_m'])
Y=np.asarray(OBS['centers_y'])
T=OBS['target_y']

def dz(z,h):
    z=np.asarray(z)
    return np.stack((np.minimum(z,h[0]),np.clip(z-h[0],0,h[1]),np.maximum(z-sum(h),0)),axis=-1)

def times(z,h,v):
    return (dz(z,h)/np.array(v)).sum(axis=-1)

def depth(t,h,v):
    v=np.array(v)
    q=np.array(h)/v[:2]
    return dz(t,q)@v

def witness():
    h=[6,30]
    v=[1000,1250,3750]
    stop=A['claimed_m']
    dt=times(stop,h,v)-times(8,h,v)
    scale=(T-Y[0])/dt
    ground=Y[0]-times(8,h,v)*scale
    assert 0<ground<Y[0]
    y=np.append(Y,T)
    direct=(y-ground)/scale
    examples=[]
    for last in [2800,3124,3400,3750,3800]:
        u=v[:2]+[last]
        z=depth(direct,h,u)
        assert np.all((ROOM[:,0]<=z[:3]) & (z[:3]<=ROOM[:,1]))
        np.testing.assert_allclose(times(z,h,u),direct,atol=1.e-14,rtol=0)
        examples.append(dict(v_m_s=u,rooms_m=z[:3],target_m=z[-1],time_if_200_s=times(200,h,u)))
    return dict(h_m=h,ground_y=ground,px_per_second_if_one_way=scale,one_way_s=direct,return_s=2*direct,examples=examples)

def solve(h,fixed,sign,speeds=None):
    # Divide all slopes by the last. At depth z, row feasibility is linear in
    # [offset / lastSlope, 1 / lastSlope, v3/v1, v3/v2, v3]. The bottom-only
    # target objective is valid after checking it lies past the last interface.
    M=[]
    E=[]
    for y,(lo,hi) in zip(Y,ROOM):
        for z,sg in [(lo,1.),(hi,-1.)]:
            r=dz(z,h)
            M.append(np.array([1.,-y,*r[:2],0.])*sg)
            E.append(-sg*r[2])
    vs=P['regional_bounds'] if speeds is None else [[v,v] for v in speeds]
    for j,(lo,hi) in enumerate(vs[:2]):
        e=np.zeros(5)
        e[2+j]=1.
        for v,sg in [(lo,1.),(hi,-1.)]:
            row=e*v
            row[4]=-1.
            M.append(row*sg)
            E.append(0.)
    objective=np.array([-1.,T,-h[0],-h[1],0.])
    x=linprog(sign*objective,A_ub=M,b_ub=E,
            bounds=[(0,0 if fixed else None),(1.e-6,None),(0,None),(0,None),vs[2]],
            method='highs',options={'primal_feasibility_tolerance':1.e-9})
    if x.status==2:return None
    if not x.success:raise ArithmeticError(x.message)
    u,k,b,c,w=x.x
    offset=u/k
    v=np.array([w/b,w/c,w])
    sec=(np.append(Y,T)*k-u)/w
    z=depth(sec,h,v)
    assert np.all(z[:3]>=ROOM[:,0]-1.e-6) and np.all(z[:3]<=ROOM[:,1]+1.e-6)
    assert z[-1]>sum(h)
    np.testing.assert_allclose(z[-1],sum(h)+objective@x.x,atol=1.e-7)
    np.testing.assert_allclose(times(z,h,v)*w/k+offset,np.append(Y,T),atol=1.e-6)
    return dict(h_m=h,v_m_s=v,ground_y=offset,room_m=z[:3],target_m=z[-1],one_way_s=sec[-1])

def grid(fixed):
    boxes=[range(int(l),int(r)+1,int(P['step_m'])) for l,r in P['layer_h_m']]
    pairs=[]
    for h in itertools.product(*boxes):
        low=solve(h,fixed,1)
        if low is None:continue
        high=solve(h,fixed,-1)
        assert high is not None and low['target_m']<=high['target_m']+1.e-6
        pairs.append((low,high))
    if not pairs:return None
    within=[x['h_m'] for x,y in pairs if x['target_m']<=A['claimed_m']<=y['target_m']]
    return dict(feasible_h=len(pairs),tested_h=np.prod([len(b) for b in boxes]),
            allowing_claim=within,smallest=min([p for p,q in pairs],key=lambda x:x['target_m']),
            largest=max([q for p,q in pairs],key=lambda x:x['target_m']))

def main():
    result=dict(plan=sha256(PLAN.read_bytes()).hexdigest(),source=sha256((HERE/P['input']).read_bytes()).hexdigest(),
        exact_example=witness(),visible_ground=grid(False),ground_at_top=grid(True))
    for name,h,vs in [('canini',[2,0],[1426,3124,3124]),('constant',[0,0],[3124]*3)]:
        result[name]=[solve(h,False,sign,vs) for sign in [1,-1]]
    for name in ['visible_ground','ground_at_top']:
        a=result[name]
        if a is not None:
            print(name,a['feasible_h'],len(a['allowing_claim']),a['smallest']['target_m'],a['largest']['target_m'])
    for row in result['exact_example']['examples']:print(row['v_m_s'],row['rooms_m'],round(row['target_m'],2))
    print(result['exact_example']['one_way_s'])
    (HERE/'delay_results.json').write_text(json.dumps(result,indent=2,default=lambda a:a.tolist(),allow_nan=False)+'\n')
if __name__=='__main__':main()
