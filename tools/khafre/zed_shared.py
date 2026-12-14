"""Lower bounds for a single shared occupancy at fixed missing volume.
Protocol https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7698425335
Use the historical directional CSV, coverage and placement assumptions as in
zed_measured.py. The independent binary shapes in views/physical177 are witnesses.
"""
import argparse
import json
import importlib.util
import math
from pathlib import Path
import time
import numpy as np
import zed_counts as z
import zed_measured as measurement
import zed_registration as reg
import zed_transport as law

PLAN = "https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7698425335"
SITES = ("casing_base", "lower_mouth_tip", "north_face_crossing_plan_with_u0",
         "north_face_crossing_full", "central_dark_block_as_belzoni_roof")
KINDS = ("north", "quad")
HERE = Path(__file__).resolve().parent


def load_trace(a):
    spec = importlib.util.spec_from_file_location("shared_cells", a.views / "physical177/check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # change only the tracing lattice. The prior witness always uses 5 by 5 by 20.
    mod.GRID = tuple(a.grid)
    return mod


def geometry(row, q, d, rho, tables, extend):
    _, key, b, angle, shift, _ = row
    u = z.rays(q)[2]
    pieces = []
    total = np.zeros_like(u)
    mask_outside = np.zeros_like(u)
    base_rock, iron, spectrum = tables
    for j, (det, area, clipped) in enumerate(law.detector(q, True)):
        part = reg.section(b, angle, shift, q, det)
        E = law.energy(part['path'], u, rho, tables)
        f, bad = law.measured(E, u, spectrum)
        take = (part["cap"] > 1.e-12) & ((area > 0) if extend else clipped)
        weights = f * area
        total += weights
        mask_outside += weights * bad
        pieces.append(dict(index=np.flatnonzero(take), sector=np.full(int(take.sum()), j, np.int32),
                           path=part['path'][take], cap=part['cap'][take], hi=part['hi'][take],
                           flux=weights[take], record=f[take]))
    g = {k: np.concatenate([v[k] for v in pieces]) for k in pieces[0]}
    den, lost = z.integrate(np.array([total, mask_outside]), q, 2)
    g.update(den=den[d["idx"]], q=q, shape=u.shape, n=len(pieces))
    cos = u.ravel()[g['index']]
    energy_cut = law.threshold(law.IRONT * law.IRONRHO * 100 / cos, iron[::-1])
    added = law.threshold(energy_cut, base_rock)
    stuff = (cos, 100*rho/cos, added, base_rock, spectrum, g["record"])
    assert np.all(np.diff(base_rock, axis=1) > 0)
    for _, _, momenta, cumulative in spectrum:
        assert (np.diff(momenta) > 0).all() and (np.diff(cumulative) < 0).all()
    g["extra"] = int((cos < np.cos(np.deg2rad(35))).sum())
    g["baseline_extrapolation"] = float(d['b'] @ (lost[d['idx']]/g["den"]) / d['b'].sum())
    lowest = law.MASS + law.threshold((g['path']-g['cap'])*stuff[1] + added, base_rock[::-1])
    _, low = law.measured(lowest, cos, spectrum)
    g['low'] = int(low.sum())
    g['min_energy'] = float(lowest.min())
    # In the extension, each positive log-grid quadrature term decreases with E.
    # The numerator x/(x+shift)^2.7 decreases for x > shift/1.7, as do both positive angular factors.
    # The largest shift for clamped cosines in [0.525,1] is below 9 GeV.
    assert lowest.min()>10 and (extend or not low.any())
    if not extend:
        old, _, _ = measurement.response(reg.prepare(b,angle,shift,q,True,0,d),d,q,rho,tables)
        for k in ('index','sector','cap','path','hi','flux','den'):
            np.testing.assert_allclose(g[k],old[k],atol=1e-11,rtol=2e-12)
    return g, stuff


def sample(g, stuff, where, u):
    t = g['cap'][where, None] * u
    F, bad = measurement.change(g, stuff, where, t)
    if bad.any() and not g['low']:
        raise ValueError("A signal ray leaves tabulated momentum support")
    if np.min(np.diff(F, axis=1)) < -2e-12:
        raise ValueError("Nonmonotone response")
    return F


def tabulate(g, stuff, n):
    cap = g['cap']
    out = np.empty((len(cap), n+1))
    step = max(64, 180000//n)
    u = np.arange(n+1)/n
    for j in range(0,len(cap),step):
        w = slice(j,j+step)
        out[w] = sample(g, stuff, w, u)
    assert np.max(abs(out[:,0])) < 3e-12
    out[:,0] = 0
    return out


def simplex(y, count):
    lo, hi = y.min()-1., y.max()
    for _ in range(46):
        t = (lo+hi)/2
        if np.clip(y-t,0,1).sum() > count:
            lo = t
        else:
            hi = t
    x = np.clip(y-(lo+hi)/2,0,1)
    assert abs(x.sum()-count) < 2e-7
    return x


def response(y, H):
    n = H.shape[1]-1
    s = np.clip(n*y,0,n)
    k = np.minimum(s.astype(int), n-1)
    i = np.arange(len(y))
    a, b = H[i,k], H[i,k+1]
    return a+(b-a)*(s-k), (b-a)*n


def choose_x(M, fwd, bwd, r, H, count, x0, steps):
    # Approximation only proposes test vectors. Neither the lower bound nor the binary replay uses an interpolated score.
    def objective(x):
        h, slope = response(M @ x, H)
        y = fwd(h)-r
        return float(y @ y), 2*(M.T @ (bwd(y)*slope)), y
    x = simplex(x0, count)
    z0 = x.copy()
    speed = 1.
    cost, grad, y = objective(x)
    start = cost
    best = cost, x.copy(), y.copy()
    step = 1./max(1.e-10, np.max(abs(grad)))
    for it in range(steps):
        v, g, _ = objective(z0)
        step *= 1.25
        for _ in range(32):
            nxt = simplex(z0-step*g, count)
            fresh, _, yy = objective(nxt)
            dx = nxt-z0
            if fresh <= v + np.einsum('i,i->',g,dx) + 0.51*np.einsum('i,i->',dx,dx)/step + 1.e-8:
                break
            step *= .5
        if fresh < best[0]:
            best = fresh,nxt.copy(),yy.copy()
        beta = (1 + np.sqrt(1+4*speed**2))/2
        if fresh <= cost and step > 1e-7:
            z0 = nxt + (nxt-x)*((speed-1)/beta)
            speed = beta
        else:
            z0, speed = nxt,1.
            step = max(step,.01/max(1e-6,np.max(abs(g))))
        cost,x = fresh,nxt
    v,x,y = best
    return x,y,[float(start-r@r),float(v-r@r)]

def supporting_slope(H, x, c):
    # Choose a hull slope near the proposed chord. The interval proof below remains valid for any finite slope.
    n = H.shape[1]-1
    ti = np.clip(x*n,0.,float(n))
    i = np.arange(len(ti))
    grid = np.arange(n+1)[None,:]
    left = np.minimum(ti.astype(int),n-1)
    right = left + 1
    v = np.where((c>=0)[:,None], H,-H)
    for _ in range(15):
        slope = (v[i,right]-v[i,left])/(right-left)
        p = np.argmin(v-slope[:,None]*grid,axis=1)
        keep = (v[i,p]-v[i,left] >= slope*(p-left)-1e-14)
        if keep.all():
            break
        left = np.where((p<=ti) & ~keep,p,left)
        right = np.where((p>ti) & ~keep,p,right)
        assert np.all(right>left)
    return n*abs(c)*slope


def slopes(H, u, c):
    ans = np.zeros_like(c)
    for j in range(0,len(u),5000):
        w = slice(j,j+5000)
        ans[w] = supporting_slope(H[w], u[w], c[w])
    return ans


def endpoints(C, S, F, K):
    # F is monotone on the complete physical interval. These inequalities deliberately do not assume convexity.
    n = F.shape[1]-1
    coord = np.arange(n+1)/n
    lines = C[:,None] * F
    linear = S[:,None]*coord
    floor = np.minimum(lines[:,:-1],lines[:,1:])-np.maximum(linear[:,:-1],linear[:,1:])
    floor = floor.min(axis=1)
    slack = (lines-linear).min(axis=1) - floor
    assert np.min(slack) >= -1e-10
    assert slack.max() <= (np.abs(S)/n).max()+1e-9
    return math.fsum(floor),math.fsum(slack)


def summary(slope, intercept, r, y, count):
    k = np.sort(slope)
    cost = math.fsum(k[:count])
    b = cost + intercept - 2*float(y@r)
    a, constant = float(y@y), float(r@r)
    scale = max(0.,.5*b/a)
    return dict(lower=scale*(b-scale*a)-constant, multiplier=scale,
                raw_lower=b-a-constant, sum_intercepts=intercept,cell_contribution=cost,
                largest_admitted=float(k[count-1]),first_omitted=float(k[count]),r2=constant,
                witness2=a,linear_term=b)


def certify(g, stuff, M, trials, count, sizes):
    for k,w in trials.items():
        w['cell_cost'] = M.T @ w['slope']
        w['floor'] = []
    for n in sizes:
        step = max(16, 170000//n)
        totals = {k:[] for k in trials}
        for j in range(0,len(g['cap']),step):
            w = slice(j,j+step)
            F = sample(g,stuff,w,np.arange(n+1)/n)
            for key,v in trials.items():
                totals[key].append(endpoints(v['co'][w],v['slope'][w],F,n))
        for key,v in trials.items():
            b = math.fsum(a[0] for a in totals[key])
            gap = math.fsum(a[1] for a in totals[key])
            record = summary(v['cell_cost'], b,v['r'],v['y'],count)
            record.update(intervals=n,endpoint_gap=gap)
            assert record['lower'] <= v['true_relaxed']+1e-6
            assert record['lower'] <= v['true_binary']+1e-6
            if v['floor']:
                assert v['floor'][-1]['lower'] <= record['lower']+1e-6
            v['floor'].append(record)


def output(w):
    return {k:v for k,v in w.items() if k not in ('slope','cell_cost','r','co')}


def exact(g, stuff, u, fwd,r):
    assert np.max(u)<1+1.e-8 and np.min(u)>-1.e-8
    v, bad = measurement.change(g,stuff,slice(None),(u*g['cap'])[:,None])
    assert not bad.any() or g['low']>0
    t = fwd(v[:,0])
    return float(t@(t-2*r)), t-r


def one(a,d,tables,helper,row):
    q = a.q
    _,key,b,theta,shift,_ = row
    g, stuff = geometry(row,q,d,a.rho,tables,a.extend)
    count = int(round(np.prod(a.grid)*.7))
    assert 10*count==7*np.prod(a.grid)
    A = helper.trace(b[0],theta,shift,g,q,z,law)
    M = A.multiply((1/g['cap'])[:,None]).tocsr()
    assert np.max(abs(M @ np.ones(A.shape[1])-1)) < 1.e-7
    H = tabulate(g,stuff,a.knots)
    data = json.loads((a.views/'physical177/evidence.json').read_bytes())
    print(key,a.q,a.grid,a.extend,M.shape,M.nnz,flush=True)
    trials = {}
    for kind in a.kinds:
        fwd,bwd,r = reg.projector(g,d,kind)
        x0 = np.full(A.shape[1],.7)
        old = data['fit'][key]['candidates'][kind]
        if np.all(np.array(a.grid)%[5,5,20]==0):
            flags = np.zeros(500)
            flags[old['air_indices_c_order']]=1
            fine = flags.reshape(5,5,20)
            for j,factor in enumerate(np.array(a.grid)//[5,5,20]):
                fine = fine.repeat(factor,axis=j)
            x0 = fine.ravel()
        prev,_ = exact(g,stuff,M@x0,fwd,r)
        if a.q in (3,5,9) and np.array_equal(a.grid,[5,5,20]) and not a.extend and a.rho==2.2:
            fixed = old['delta'][kind] if q==3 else data['verification'][f'{key}/{q}']['candidate_delta'][kind][kind]
            assert abs(prev-fixed)<1.e-6,(prev,fixed)
        x,y,approx = choose_x(M,fwd,bwd,r,H,count,x0,a.steps)
        u = M@x
        true_relaxed,y = exact(g,stuff,u,fwd,r)
        binary = np.zeros(len(x))
        binary[np.argsort(-x,kind="stable")[:count]]=1.
        true_binary,_ = exact(g,stuff,M@binary,fwd,r)
        c = 2*bwd(y)
        m = slopes(H,u,c)
        trials[kind] = dict(y=y,r=r,co=c,slope=m,x=x,old_replay=prev,approx=approx,
                            true_relaxed=true_relaxed,true_binary=true_binary,
                            positive_coefficients=int((c>0).sum()),negative_coefficients=int((c<0).sum()))
        print(kind,'old, candidate, rounded',prev,true_relaxed,true_binary,flush=True)
    certify(g,stuff,M,trials,count,a.intervals)
    for k,w in trials.items():
        print(key,k,[(v['intervals'],round(v['lower'],4),round(v['endpoint_gap'],3)) for v in w['floor']],flush=True)
    return dict(site=key,rotation_deg=theta,shift=shift,box=b,air_cells=count,nnz=M.nnz,nrays=M.shape[0],
                additional_rays=g['extra'],low_support_rays=g['low'],min_energy_GeV=g['min_energy'],baseline_extrapolation=g['baseline_extrapolation'],
                cases={k:output(w) for k,w in trials.items()})


def save(path,data):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data,indent=1,allow_nan=False,default=lambda v:v.tolist())+"\n")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--tables",type=Path,required=True)
    p.add_argument("--views",type=Path,default=HERE/"views")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--grid",type=int,nargs=3,default=[5,5,20])
    p.add_argument("--q",type=int,default=9)
    p.add_argument("--rho",type=float,default=2.2)
    p.add_argument("--sites",choices=SITES,nargs="+",default=SITES[:2])
    p.add_argument("--kinds",choices=KINDS,nargs="+",default=KINDS)
    p.add_argument("--extend",action="store_true")
    p.add_argument("--steps",type=int,default=90)
    p.add_argument("--knots",type=int,default=32)
    p.add_argument("--intervals",type=int,nargs="+",default=[32,128])
    a = p.parse_args()
    a.coverage = a.inputs/"coverage.json"
    a.registrations = a.views/"tie94/ties.json"
    helper = load_trace(a)
    d = z.dataset(a.inputs/"directions.csv")
    tables = law.load_tables(a.tables, False)
    rows = {r[1]:r for r in reg.rows(a) if r[0]=="137" and r[-1]}
    source = [a.coverage,a.registrations,a.inputs/"directions.csv",a.views/'physical177/evidence.json',
              *(a.tables/name for name in (*law.FILES,*law.DATA))]
    result = dict(plan=PLAN,scope="Only the named mesh, trigger and discrete angular measure. The lower bound uses monotone intervals and exact fractional volume allocation on that mesh. Floating arithmetic, no directed rounding. Lower below zero is inconclusive unless a feasible placement also fits better.",method="A normalized chord matrix maps cell fractions to fractions of a ray chord. A first-order optimizer proposes weights. Its convergence has no bearing on the lower bound. Evaluate the dual line for every chord fraction using interval endpoints and then minimize exactly over equal-volume cells.", input_sha256={v.name:reg.digest(v) for v in source},q=a.q,rho=a.rho,grid=a.grid,steps=a.steps,knots=a.knots,allow_migration=a.extend,observations=int(d['seen'].sum()),scores={})
    for key in a.sites:
        result['scores'][key] = one(a,d,tables,helper,rows[key])
        save(a.out,result)
        time.sleep(.12)


if __name__=="__main__":
    main()
