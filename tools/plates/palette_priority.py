"""Fixed row-order and horizontal spacing checks. See palette_priority_plan.json.
Usage: python palette_priority.py DATA.npz PACKAGE.zip OUT.json
"""
# Use one order of the 905 entries, even on unseen RGB triples.
from palette_limits import Study, np, sys, json, time, Path, digest, HERE, corr, read, sha
from enlargements import readback
import hashlib
PLAN=HERE/'palette_priority_plan.json'
assert digest(PLAN)=='b54d4f96e0bc450a7341ceab3d0c9735f092f73d20e85dade47a2c0ac881e1cb'


def groups(cols,lut):
    col,ix=[],[]
    p=lut.astype('i')
    for i in range(0,len(cols),512):
        c=cols[i:i+512].astype('i')
        d=(c*c).sum(axis=1,dtype='i')[:,None]+(p*p).sum(axis=1,dtype='i')-2*c@p.T
        a,b=np.nonzero(d==d.min(axis=1)[:,None])
        col.extend(a+i)
        ix.extend(b)
    return np.array(col),np.array(ix)


class Panel:
    def __init__(self,k,data,sizes):
        self.k=k
        self.cols,self.ix,self.ref,self.m=[data[n+k] for n in ('col','inv','ref','use')]
        self.sx,self.sy=(1.,1.) if k=='24' else sizes[k]['x0_y0_sx_sy'][2:]
        self.g,self.r=groups(self.cols,data['pad' if k=='24' else 'raw'])
        self.start=np.cumsum(np.r_[0,np.bincount(self.g)[:-1]])
        self.vals=(np.arange(905)/904).astype('f').astype(float)
        self.lo=self.vals[np.minimum.reduceat(self.r,self.start)]
        self.hi=self.vals[np.maximum.reduceat(self.r,self.start)]
        self.span=self.hi-self.lo
        self.tied=(self.span[self.g]>0)

    def choose(self,perm):
        rank=np.argsort(perm)
        assert np.array_equal(perm[rank],np.arange(905))
        ix=perm[np.minimum.reduceat(rank[self.r],self.start)]
        return self.vals[ix]

    def priority(self,g):
        # A row gets an early slot if picking it is useful for many weighted triples at once.
        # Recompute gains only on the remaining triples after each choice.
        ix=self.tied&(g[self.g]!=0)
        r,t=self.r[ix],self.g[ix]
        benefit=g[t]*(.5*(self.lo[t]+self.hi[t])-self.vals[r])
        order=[]
        while len(t):
            score=np.bincount(r,weights=benefit,minlength=905)
            with_entry=np.bincount(r,minlength=905)>0
            j=int(np.argmax(np.where(with_entry,score,-np.inf)))
            order.append(j)
            closed=np.zeros(len(g),dtype=bool)
            closed[t[r==j]]=True
            keep=~closed[t]
            r,t,benefit=r[keep],t[keep],benefit[keep]
        return np.r_[order,np.setdiff1d(np.arange(905),order)].astype(int)

    def model(self,v,local):
        flip=lambda a:a if v else a.T
        lo,hi=(2,40 if v else 90) if self.k=='24' else (round(3/self.sy) if v else 10,round(75/(self.sy if v else self.sx)))
        return Study(flip(self.ix),flip(self.m),flip(self.ref),self.lo,self.hi,np.arange(lo,hi+1),local)

    def full(self,x):
        val=x[self.ix]
        hits=[]
        for a in [0,1]:
            if self.k=='24':
                hi=40 if a==0 else 90
                from decompose import parts
                u,_,w=parts(val if not a else val.T,self.m if not a else self.m.T)
                hits.extend(int(corr(z,z,hi)[2:].argmin()+2) for z in (u,w))
            else:
                b=readback(val,self.m,a,self.sx if a else self.sy)
                hits.extend(int(b[j]) for j in ('global','per_transition'))
        return hits


def tighter(a):
    # For any two adjacent pixels, identical RGB means identical error. Start with the difference interval.
    r=a.rad[a.inv]
    h=(r[:-1]+r[1:])*a.used*(a.inv[:-1]!=a.inv[1:])
    energy2=2*(h*h).sum()
    mean=h.sum(axis=1,keepdims=True)/a.count if a.local else h.sum()/a.N
    # |(I-P)Dv| is bounded pointwise by h + P h. P is the averaging operator on this support.
    e=(h+mean)*a.used
    rem=corr(e,e,int(a.lags[-1]))
    rows=[]
    for k in a.lags:
        if k==a.win:continue
        k=int(k)
        g=a.linear(k)-a.pivot
        loss=np.sum(abs(g)*a.rad)
        gap=a.mid[k]-a.mid[a.win]
        cost=min(energy2,rem[k]+rem[a.win])
        lower=(gap-loss-cost)/a.energy
        rows.append(dict(k=k,midpoint=float(gap/a.energy),linear=float(loss/a.energy),remainder=float(cost/a.energy),lower=float(lower)))
        if k%3==0:time.sleep(.05)
    rows.sort(key=lambda x:x['lower'])
    remaining=[q['k'] for q in rows if q['lower']<=1.e-7]+[a.win]
    return dict(checked=len(rows),remaining=sorted(remaining),guard=1.e-7,comparisons=rows)


def iterate(a,k,target,max_iter):
    def diff(z):return (z[:-k]*z[k:]).sum()-(z[:-a.win]*z[a.win:]).sum()
    x0=a.z
    x=x0
    best=np.inf
    history=[]
    for n in range(max_iter):
        a.z=x
        g=a.linear(k)-a.linear(a.win)
        a.z=x0
        choices=target(g)
        p=choices[1]
        x1=a.transform(p[a.inv])
        cost=diff(x1)/a.energy
        if cost<best:best=cost;choice=choices
        if cost< -1.e-6 or any(abs(t-cost)<1.e-12 for t in history):break
        history.append(float(cost))
        if n%2==1:x=.7*x1+.3*x
        else:x=x1
    row=dict(aim=int(k),cost=float(best),steps=n+1)
    if best < -1.e-6:
        y=a.transform(choice[1][a.inv])
        direct=np.array([(y[:-j]*y[j:]).sum() for j in a.lags])/(y*y).sum()
        u=int(a.lags[direct.argmin()])
        assert u!=a.win and direct.min()+1.e-7<direct[a.win-a.lags[0]]
        row.update(was=a.win,now=u,score=float(direct.min()),previous=float(direct[a.win-a.lags[0]]))
    return row,choice

def run(source,package,out):
    _,sizes,tables=read(Path(package))
    with np.load(source,allow_pickle=False) as data:
        views={k:Panel(k,data,sizes) for k in ['24','25','26','27']}
    for k,b in views.items():
        assert np.array_equal(b.ref,tables[int(k)]['v']) and np.array_equal(b.m,tables[int(k)]['valido'])
    outdata=dict(plan=digest(PLAN),code=digest(Path(__file__)),archive=digest(Path(package)),horizontal={},cases={},controls={},held='Only other panels. Each row contains vertical global, vertical local, horizontal global and horizontal local.')
    def save():
        out.write_text(json.dumps(outdata,indent=1,allow_nan=False)+'\n')
    def scan(perm):
        res={}
        for key,b in views.items():
            res[key]=b.full(b.choose(perm))
            time.sleep(.11)
        return res
    for local in (False,True):
        a=views['24'].model(False,local)
        r=tighter(a)
        outdata['horizontal']['per_transition' if local else 'global']=r
        print('Remaining',local,r['remaining'],flush=True)
        save()
    for k,v,local,aim in [('24',False,False,51),('24',False,True,51),('24',True,False,15),('24',True,True,19),('26',True,False,171),('26',True,True,96),('25',True,True,84)]:
        b=views[k]
        a=b.model(v,local)
        def target(g):
            perm=b.priority(g)
            return perm,b.choose(perm)
        r,(perm,y)=iterate(a,aim,target,4)
        z=scan(perm)
        assert z[k][(0 if v else 2)+int(local)]==r.get('now',a.win) or ('now' not in r)
        name=k+('_V' if v else '_H')+('_local' if local else '_global')
        print(name,r,z,flush=True)
        outdata['cases'][name]=dict(**r,order=perm.tolist(),full_lags=z)
        save()
    b=views['25']
    a=b.model(True,True)
    cases=outdata['open_case']=[]
    def endpoint(g):return None,np.where(g<0,a.hi,a.lo)
    for j in sorted((q for q in a.lags if q!=a.win),key=lambda q:a.mid[q])[:12]:
        r,(_,y)=iterate(a,int(j),endpoint,16)
        print('25',r,flush=True)
        cases.append(r)
        if 'now' in r:
            r.update(chosen_sha=sha(np.rint(y*904).astype('<u2')),full_lags=b.full(y))
            break
        time.sleep(.15)
    save()
    for salt in range(16):
        key=lambda j:hashlib.sha256(f'Giza RGB {salt} {j}'.encode('ascii')).digest()
        perm=np.asarray(sorted(range(905),key=key))
        outdata['controls'][salt]=scan(perm)
        save()
    print(digest(out))


if __name__=='__main__':run(sys.argv[1],sys.argv[2],Path(sys.argv[3]))

