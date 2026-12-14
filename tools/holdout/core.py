"""Frozen components for https://github.com/kravtsovd/giza-radar-check/issues/25
Use earlier field labels only for the distribution forecast. No access to new keys.
"""
from pathlib import Path
import sys, json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'validation'))
import judge
import evaluate as e
from evaluate import require,load,digest,locked

PLAN_SHA="ca9f46a8853ae2b69991e0c66321c654922916a36663235b02be05b8561db347"
PLAN=load(HERE/'plan.json')
require(digest(HERE/'plan.json')==PLAN_SHA,'Wrong plan')
require(PLAN['predecessor_sha256']==judge.DESIGN,'Wrong parent experiment')
GRID=.25*np.arange(1,201)
SITES=judge.SITES
LETTERS=tuple(PLAN['field_protocols'])


def code():
    canonical=judge.code()
    return dict(protocol=PLAN_SHA, parent=canonical, components={
        name:locked(HERE,name+'.sha256') for name in ['core','forecast','score']})


def read_fields(register, folders):
    # keep the submitted order for forecasts and use sorted IDs only for scoring.
    require(set(register)==set(LETTERS) and len(folders)==len(LETTERS),'Wrong source pools')
    rows=[]
    for area,folder in zip(LETTERS,folders):
        hashes=register[area]
        require(set(hashes)=={'protocol.json','targets.json','key.json'},'Wrong field receipt')
        require(hashes['protocol.json']==PLAN['field_protocols'][area],'Protocol change')
        for fn in ['protocol.json','targets.json']:
            require(digest(folder/fn)==hashes[fn],'Changed '+area+' '+fn)
        records=load(folder/'targets.json')['targets']
        require(isinstance(records,list) and len(records)<=40,'Ineligible series size')
        for r in records:
            require(set(r)=={'id','building_group','lat','lon','horizontal_uncertainty_m'},'Unexpected data')
            require(all(type(r[k])==str and r[k].strip()==r[k] and len(r[k])>0 for k in ['id','building_group']),
                    'Bad ID or group')
            require(28<r['lat']<31 and 30<r['lon']<32 and 0<=r['horizontal_uncertainty_m']<float('inf'),
                    'Bad coordinate')
            rows.append(dict(r,id=area+r['id'],building_group=area+r['building_group']))
    require(rows and len({r['id'] for r in rows})==len(rows),'Empty or duplicate targets')
    return rows


def train(paths):
    require(len(paths)==2,'Both prior keys required')
    groups=[]
    centers=[]
    for info,path in zip(PLAN['training'],paths):
        require(digest(path)==info['sha256'],'Only the original training keys may be used')
        earlier=load(path)['answers']
        require(len(earlier)==info['n'],'Training membership changed')
        for k in sorted(earlier):
            groups.append(str(info['trial'])+'_'+earlier[k]['structure_group'])
            centers.append(float(earlier[k]['depth_m']))
    g=np.array(groups)
    require(len(g)==110 and len(set(g))==75,'Training groups changed')
    a=np.exp(-.5*((GRID-np.array(centers)[:,None])/1.5)**2)
    p=.95*np.sum((a/a.sum(1,keepdims=True))*judge.equal_weights(g)[:,None],axis=0)+.05/len(GRID)
    require(abs(p.sum()-1)<1.e-12 and p.min()>0,'Not a distribution')
    return p


def lower(p):
    return float(GRID[np.searchsorted(p.cumsum(),.5,side='left')])


def reweight(p,curves):
    # The same floor applies to center and both rotated comparisons. No fitting to labels.
    value={'prior':dict(mass=p,median_m=lower(p))}
    for k in SITES:
        r=[x for x in SITES if x!=k]
        a=np.asarray(curves[k])
        require(a.shape==p.shape and np.isfinite(a).all() and np.all((a>=0.)&(a<=1.+1.e-12)),'Profile out of range')
        mass=p*(.10+a)/(.10+.5*(np.asarray(curves[r[0]])+np.asarray(curves[r[1]])))
        mass/=mass.sum()
        require(mass.min()>0. and abs(mass.sum()-1)<1.e-12,'Invalid mass')
        value[k]=dict(mass=mass,median_m=lower(mass))
    return value

