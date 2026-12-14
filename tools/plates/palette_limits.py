"""Worst-case tied nearest color assignments. See palette_limits_plan.json for scope.
python palette_limits.py DATA.npz PACKAGE.zip OUTPUT.json [24 25 26 27]
Prepare DATA with palette_platform.py. Keep numeric input files local.
"""
# The denominator is common, so only differences of unnormalised numerators matter.
import sys, json, time
from pathlib import Path
import numpy as np
from palette_versions import choices, read, digest, HERE
from palette_platform import sha
from decompose import corr
from crop_edges import path
PLAN=HERE/'palette_limits_plan.json'
assert digest(PLAN)=='3a473a5525590718be172b99b7ce4431234ce52e23520a31b6445d267baec2fb'


class Study:
    def __init__(self,index,keep,stored,lo,hi,lags,local):
        self.inv=index
        self.mask=keep
        self.local=local
        self.lags=lags
        self.used=keep[1:]&keep[:-1]
        self.count=self.used.sum(axis=1,keepdims=True).clip(min=1)
        self.N=self.used.sum()
        self.lo,self.hi=lo,hi
        self.rad=.5*(hi-lo)
        self.center=.5*(hi+lo)
        self.z=self.transform(self.center[index])
        self.energy=(self.z**2).sum()
        self.ic=np.flatnonzero((self.rad[index]>0)&keep)
        self.cols=index.ravel()[self.ic]
        # The center minus any chosen value is bounded by rad. Taking the first difference
        # gives rad_i + rad_{i+1}. Both mean subtractions are orthogonal projections.
        h=self.rad[index]
        maxdiff=(h[:-1]+h[1:])*self.used
        self.limit2=(maxdiff**2).sum()
        self.mid=corr(self.z,self.z,lags[-1])
        base=self.transform(stored)
        curve=corr(base,base,lags[-1])
        self.win=int(lags[curve[lags].argmin()])
        self.norm=curve[0]
        self.old=curve/curve[0]
        self.pivot=self.linear(self.win)
        assert self.norm>self.limit2
        # Each individual lag has linear error at most 2 ||z|| ||dy||.
        self.broad=4*np.sqrt(self.energy*self.limit2)+2*self.limit2

    def project(self,x):
        a=x*self.used
        if self.local:return (a-a.sum(axis=1,keepdims=True)/self.count)*self.used
        return (a-a.sum()/self.N)*self.used

    def transform(self,x):
        return self.project(x[1:].astype(float)-x[:-1])

    def linear(self,k):
        # The derivative of sum(z_i z_{i+k}) is z_{i+k}+z_{i-k} with zero extension.
        a=np.zeros_like(self.z)
        a[k:]+=self.z[:-k]
        a[:-k]+=self.z[k:]
        adj=self.project(a)
        grad=np.zeros(self.inv.shape)
        grad[1:]+=adj
        grad[:-1]-=adj
        return np.bincount(self.cols,weights=grad.ravel()[self.ic],minlength=len(self.rad))

    def certificate(self,k):
        gap=float(self.mid[k]-self.mid[self.win])
        if gap-self.broad>1.e-7*self.energy:
            return (gap-self.broad)/self.energy, None, gap, None
        g=self.linear(k)-self.pivot
        loss=np.sum(np.abs(g)*self.rad)
        # |sum(e_i e_{i+k})-sum(e_i e_{i+b})| <= 2||e||^2 for every lag k and b.
        return (gap-loss-2*self.limit2)/self.energy,g,gap,loss

    def trial(self,x,k):
        # Endpoints are actual nearest indices. Float expansion promotes the saved float32 values.
        assert ((x==self.lo)|(x==self.hi)).all()
        a=x[self.inv]
        z=self.transform(a)
        c=corr(z,z,self.lags[-1])
        other=int(self.lags[c[self.lags].argmin()])
        c=c/c[0]
        if c[self.win]-c[other]<1.e-7:return None
        ds=np.array([(z[:-j]*z[j:]).sum() for j in self.lags])/(z*z).sum()
        assert abs(ds-c[self.lags]).max()<1.e-9
        assert self.lags[ds.argmin()]==other
        return dict(entered_against=int(k),new_lag=other,score=float(c[other]),old_score=float(c[self.win]),
                    color_order='unique triples, ascending lexicographic, including masked pixels',
                    index_vector_sha256=sha(np.rint(904*x).astype('<u2')),
                    changed_to_high=int(((x==self.hi)&(self.hi>self.lo)).sum()),
                    image_sha256=sha(a.astype('<f4')))

    def report(self,sy=None):
        rivals=[int(k) for k in self.lags if k!=self.win]
        rivals.sort(key=lambda k:self.mid[k])
        row=dict(window=[int(self.lags[0]),int(self.lags[-1])],saved=self.win,
                 midpoint=int(self.lags[self.mid[self.lags].argmin()]),second=int(sorted(rivals,key=lambda k:self.old[k])[0]),
                 saved_energy=float(self.norm),mid_energy=float(self.energy),
                 quadratic_bound=float(2*self.limit2/self.energy),rounding_guard=1.e-7)
        vals=[]
        for k in rivals:
            lower,g,gap,loss=self.certificate(k)
            vals.append(dict(lag=k,bound=float(lower),mid_gap=float(gap/self.energy),
                             linear_loss=None if loss is None else float(loss/self.energy)))
            if lower<=1.e-7:
                assert g is not None
                x=np.where(g<0,self.hi,self.lo)
                proof=self.trial(x,k)
                if proof:
                    # Independently verify the exact linear and quadratic expansion on this witness.
                    dy=self.transform(x[self.inv]-self.center[self.inv])
                    direct=lambda z: (z[:-k]*z[k:]).sum()-(z[:-self.win]*z[self.win:]).sum()
                    assert abs(direct(dy))<=2*self.limit2+1.e-10
                    assert abs(direct(self.z+dy)-gap+loss-direct(dy))<1.e-9*self.energy
                    row['witness']=proof
                    if sy is not None:proof['path']=path(x[self.inv].astype('f'),self.mask,sy)['intervals']
                    break
            if len(vals)%5==0:time.sleep(.03)
        vals.sort(key=lambda q:q['bound'])
        row.update(status='counterexample' if 'witness' in row else 'certified' if vals[0]['bound']>1.e-7 else 'open',
                   checked=len(vals),could_not_exclude=[v['lag'] for v in vals if v['bound']<=1.e-7],weakest=vals[:3])
        return row


def run(file,package,out,figs):
    _,sizes,_=read(Path(package))
    results=dict(plan=digest(PLAN),code=digest(Path(__file__)),archive=digest(Path(package)),figures={})
    with np.load(file,allow_pickle=False) as data:
        for k in figs:
            lut=data['pad' if k=='24' else 'raw']
            cols,ix,a,m=[data[n+k] for n in ('col','inv','ref','use')]
            c0,inv,t=choices(cols[:,None],lut)
            assert np.array_equal(cols,c0)
            assert np.array_equal(inv.reshape(-1),np.arange(len(cols)))
            lo,hi=[(t[q]/904).astype('f').astype(float) for q in ['lo','hi']]
            assert np.all((lo[ix]<=a)&(a<=hi[ix]))
            item=results['figures'][k]=dict(valid=int(m.sum()),tied=int(((lo[ix]!=hi[ix])&m).sum()),
                  col_count=len(cols),col_tied=int((lo<hi).sum()),distinct_valid_ties=int((lo[np.unique(ix[m])]<hi[np.unique(ix[m])]).sum()),tests={})
            if k!='24':sx,sy=sizes[k]['x0_y0_sx_sy'][2:]
            def test(tag,s,v,local,low,high):
                sl=lambda a:a[s] if v else a[s].T
                model=Study(sl(ix),sl(m),sl(a),lo,hi,np.arange(low,high+1),local)
                r=model.report(sy if k=='26' and v else None)
                item['tests'][tag]=r
                print(k,tag,r['saved'],r['status'],r.get('witness',{}).get('new_lag'),round(r['weakest'][0]['bound'],7),len(r['could_not_exclude']),flush=True)
                out.write_text(json.dumps(results,indent=1,allow_nan=False)+'\n')
            from itertools import product
            for v,local in product([True,False],[False,True]):
                name=('V' if v else 'H')+('_local' if local else '_global')
                low,high=(2,40 if v else 90) if k=='24' else (round(3/sy) if v else 10,round(75/(sy if v else sx)))
                test(name,np.s_[:,:],v,local,low,high)
            if k=='24':
                for x,y,b in product([448,449],[406,407],[511,512]):
                    test('box_%d_%d_%d'%(x,y,b),np.s_[y:b,x:667],True,True,2,40)
    print(digest(out))


if __name__=='__main__':run(sys.argv[1],sys.argv[2],Path(sys.argv[3]),sys.argv[4:] or ['24','25','26','27'])

