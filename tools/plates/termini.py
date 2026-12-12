"""Test compatibility of the green plan and the eight ellipse centers.

All 40,320 permutations and eight symmetries. The numerical fits below are
to drawing coordinates conditional on assumptions in termini_plan.json.
"""
# maintain separate fits in the image and on a putative lower square.
from pathlib import Path
from itertools import permutations,combinations
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import argparse
import numpy as np
import json
import clearance as top
from termini_transfer import fit,project,digest,HERE,PLAN,TIE,locked,save

U=top.U
BASE=np.array(TIE['base_vertices_left_back_right_front'],float)
DEEP=np.array(TIE['lower_vertices_left_back_right_front'],float)
SIDE=PLAN['input']['side_m']
TMP=np.asarray(list(permutations(range(8))),dtype=np.int16)
ROWS=np.arange(8)
SYMS=np.array([np.roll(np.arange(4)[::r],i) for r in (1,-1) for i in range(4)])

def unpack(file):
    data=json.loads(file.read_text())
    assert data['source_sha256']==digest(HERE/'termini_transfer.py')
    assert data['plan']==digest(HERE/'termini_plan.json')
    assert data['ties_sha256']==digest(HERE/'termini_ties.json')
    assert PLAN['input']['coordinates_sha256']==digest(HERE.parent/'khafre'/'protocol.json')
    el=np.array([row['parameters'] for row in data['ellipses']])
    mats={}
    for mode in ('affine','projective'):
        mat=np.eye(3)
        for key in ('deep_right','right_left','left_wire'):
            mat=data['links'][key][mode]@mat
        mats[mode]=mat
    return data,el,mats

def ring(el,n):
    a=np.arange(n)*2*np.pi/n
    rows=[]
    for x,y,r,s,t in el:
        u,v=r*np.cos(a),s*np.sin(a)
        rows.append(np.column_stack((x+u*np.cos(t)-v*np.sin(t),y+u*np.sin(t)+v*np.cos(t))))
    return np.array(rows)

def ellipse_norm(points,el):
    x,y,a,b,t=el.T
    p,q=points[:,0,None]-x,points[:,1,None]-y
    return np.hypot((p*np.cos(t)+q*np.sin(t))/a,(-p*np.sin(t)+q*np.cos(t))/b)

def matches(d):
    cost=d[ROWS,TMP]
    rms=(cost**2).mean(1)**.5
    worst=cost.max(1)
    m=int(np.argmin(rms))
    w=int(np.argmin(worst))
    def detail(i):
        return dict(order_1_to_8=TMP[i]+1,rms=rms[i],worst=worst[i],minimum=cost[i].min(),
                    mean=cost[i].mean(),distances=cost[i])
    r,c=linear_sum_assignment(d*d)
    np.testing.assert_allclose(rms[m]**2,np.mean(d[r,c]**2),rtol=1e-10,atol=1e-10)
    return dict(least_squares=detail(m),minimax=detail(w),at_most_10=int(np.max((cost<=10).sum(1))),
                at_most_20=int(np.max((cost<=20).sum(1))))

def refit_affine(x,y):
    # No square constraint. Six free parameters. The held-one-out residual
    # here is conditional on a permutation chosen using all centers.
    z=np.column_stack([x,np.ones(len(x))])
    hat=z@np.linalg.pinv(z)
    res=(hat-np.eye(len(x)))@y[TMP]
    rms=np.mean(np.sum(res**2,axis=2),axis=1)**.5
    g=TMP[np.argmin(rms)]
    m=fit(x,y[g])
    d=np.linalg.norm(project(m,x)-y[g],axis=1)
    v=d/(1-np.diag(hat))
    return dict(order_1_to_8=g+1,transform=m,rms=rms.min(),distances=d,
                conditional_delete_one_errors=v,rms_delete_one=np.sqrt(np.mean(v**2)),
                next_rms=float(np.partition(rms,1)[1]))

def inverse(m,x):
    return project(np.linalg.inv(m),x)

def row(m,uv,tc,el,ring_pix,sens=True):
    screen_pred=project(m,uv)
    screen_obs=project(tc,el[:,:2])
    real_obs=inverse(m,screen_obs)*SIDE
    in_image=matches(cdist(screen_pred,screen_obs))
    in_m=matches(cdist(uv*SIDE,real_obs))
    norm=ellipse_norm(inverse(tc,screen_pred),el)
    rel=norm[ROWS,TMP]
    i=np.argmin(rel.max(1))
    item=dict(predicted_px=screen_pred,observed_side_coordinates_m=real_obs,
              px=in_image,metres=in_m,ellipse_interiors=dict(most_inside=int((rel<=1).sum(1).max()),
              required_radius_multiplier=rel.max(1)[i],order_1_to_8=TMP[i]+1))
    if sens:
        outline_m=inverse(m,project(tc,ring_pix))*SIDE
        outlines=outline_m.reshape(-1,2)
        err=cdist(uv*SIDE,outlines).reshape(8,8,-1).min(2)
        err[norm<=1]=0.
        item['ellipse_disk_m']=matches(err)
        item['max_half_step_m']=float(np.linalg.norm(np.diff(np.concatenate([outline_m,outline_m[:,:1]],axis=1),axis=1),axis=2).max()/2)
        delta=real_obs.mean(0)-(uv*SIDE).mean(0)
        item['free_translation_m']=dict(translation=delta,after=matches(cdist(uv*SIDE+delta,real_obs)))
    return item

def predict(uv,lower,mode,mat,el,ring_pix,sens=True):
    b=fit(U,lower,mode)
    turns=[]
    for g in SYMS:
        m=b@fit(U,U[g])
        turns.append(dict(symmetry=g,projection=m,**row(m,uv,mat,el,ring_pix,sens)))
    summary={}
    fields=['px','metres']+(['ellipse_disk_m'] if sens else [])
    for f in fields:
        for sub,key in [('least_squares','rms'),('minimax','worst')]:
            i=min(range(8),key=lambda j:turns[j][f][sub][key])
            summary[f+'_'+key]=dict(index=i,value=turns[i][f][sub][key])
    summary.update(most_inside=max(v['ellipse_interiors']['most_inside'] for v in turns),
                   at_most_10m=max(v['metres']['at_most_10'] for v in turns),
                   at_most_20m=max(v['metres']['at_most_20'] for v in turns))
    if sens:
        best=min(range(8),key=lambda j:turns[j]['free_translation_m']['after']['least_squares']['rms'])
        summary['after_translation']=dict(index=best,**turns[best]['free_translation_m']['after']['least_squares'])
    return dict(summary=summary,details=turns if sens else None)

def main(file):
    data,el,mats=unpack(file)
    uv=top.project(top.C,top.tips)
    sky=np.asarray(top.roof())
    base_eval={}
    for name,sq in [('base',BASE),('lower',DEEP)]:
        f=fit(U,sq)
        p=fit(U,sq,'projective')
        base_eval[name]=dict(affine_errors_px=np.linalg.norm(project(f,U)-sq,axis=1),
               affine_midpoint=project(f,[.5,.5]),diagonal_crossing=project(p,[.5,.5]),
               diagonal_midpoint_gap=np.linalg.norm((sq[0]+sq[2]-sq[1]-sq[3])/2),
               projection=p)
    orig=project(mats['affine'],el[:,:2])
    alt=project(mats['projective'],el[:,:2])
    print('nominal observed px',orig.round(2).tolist(),'alternative shifts',np.linalg.norm(orig-alt,axis=1).round(2))
    print('drawn corner errors',[(k,round(v['affine_errors_px'].mean(),1),round(v['diagonal_midpoint_gap'],1)) for k,v in base_eval.items()])
    models={}
    rings=ring(el,2048)
    for name,plan,reg in [('main',uv,'affine'),('registration',uv,'projective'),('roof',sky,'affine')]:
        for mode in ['projective','affine']:
            result=predict(plan,DEEP,mode,mats[reg],el,rings,name=='main')
            s=result['summary']
            print(name,mode,{k:round(v['value'],3) if isinstance(v,dict) and 'value' in v else v for k,v in s.items() if k!='after_translation'},
                  'free shift rms',round(float(s['after_translation']['rms']),3) if 'after_translation' in s else '-')
            models[name+'_'+mode]=result
    full=refit_affine(uv,orig)
    print('free affine',full['rms'],full['order_1_to_8'],full['rms_delete_one'])
    return dict(code=digest(Path(__file__)),registration_sha256=digest(file),
                plan_uv=uv,triangle_uv=sky,registration=mats,
                observed_centers_px=orig,alternative_centers_px=alt,
                drawn_square=base_eval,models=models,free_affine=full,
                tests='The 10 m and 20 m counters apply only to metre rows. Ellipse distance is sampled to subpixel resolution. Free translation minimizes average squared error. No movement of individual marks was fitted.')

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path,default=HERE/'termini_transfer.json')
    cli.add_argument('--output',type=Path,default=HERE/'termini_result.json')
    args=cli.parse_args()
    save(args.output,main(args.source))
