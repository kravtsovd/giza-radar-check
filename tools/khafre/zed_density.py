"""Can the same extra mass above the target erase a 70 percent contrast?
https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7700326957
The source mask and this constructed pattern were chosen with knowledge of all 750 cells.
No interpretation as held-out measurements, probability or observed geology is intended.
"""
import argparse
import base64
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from zed_aperture import aperture,chords,law,z
from zed_outer import dataset,reg,save
from zed_pose import CASES,clear_room

PLAN="https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7700326957"
parser = argparse.ArgumentParser(description=__doc__)
for arg in ("inputs","tables","folder","out","views"):
    parser.add_argument("--"+arg,type=Path,required=True)
parser.add_argument("--q",type=int,default=9)
parser.add_argument("--order",type=int,default=3)
parser.add_argument("--levels",type=int,default=8)
parser.add_argument("--cases",choices=["lower","level"],nargs="+",default=["lower","level"])
parser.add_argument("--sites",choices=["casing_base","lower_mouth_tip"],nargs="+",default=["casing_base","lower_mouth_tip"])
args=parser.parse_args()
args.coverage=args.inputs/"coverage.json"
args.registrations=args.views/"tie94/ties.json"
data=dataset(args.inputs/"directions.csv")[0]
rows={r[1]:r for r in reg.rows(args) if r[0]=="137"}
tables=law.load_tables(args.tables,False)
source=args.folder/"pose190b.json"
seeds=json.loads(source.read_text())
q=args.q
e, n, u, theta_jac, _ = z.rays(q)
weights = np.broadcast_to(theta_jac[:, None], u.shape) * u
b = data["b"]
Q = data["nuisance"]["quad"]
resid = z.residual(data["r"], Q)

def one(key, case):
    _, _, boxes, yaw, shift, _ = rows[key]
    dx, dy, height, ridge = CASES[case]
    room, _, _ = clear_room((dx, dy, height), ridge)
    encoded = seeds["sites"][key][case]["trials"]["None/any"]["mask"]
    mask = np.unpackbits(np.frombuffer(base64.b64decode(encoded), dtype=np.uint8), bitorder="little")
    assert len(mask) == 4000 and mask.sum() == 2800
    density = None
    options = np.linspace(0., .50, 21)
    signals = np.zeros((2, len(options) + 1, *u.shape))
    assert float(boxes[0][3]+shift[2])<=30.
    for xx, yy, area in aperture(e, n, args.order):
        use = area > 0
        ii = np.flatnonzero(use)
        E, N, U = e[use], n[use], u[use]
        X, Y = xx[use] - z.APP[0], yy[use] - z.APP[1]
        L, indices, width, T = chords(boxes[0], yaw, shift, X + dx, Y + dy, E, N, height)
        L, depth = room(L, xx[use], yy[use], E, N, U, wt=area[use] * weights[use] / U)
        added = law.threshold(law.threshold(depth * law.IRONRHO * 100 / U, tables[1][::-1]), tables[0])
        def flux(distance):
            threshold = law.MASS + law.threshold(220 * distance / U + added, tables[0][::-1])
            return law.measured(threshold, U, tables[2])[0]
        reference = flux(L)
        a = np.zeros_like(L)
        a[indices] = width * (T @ mask)
        # The ideal point detector ray determines
        # its density. The finite detector traces shifted paths through it.
        if density is None:
            plane_length, mid_indices, mid_width, mid_trace = chords(
                boxes[0], yaw, shift, np.full(e.size, dx), np.full(n.size, dy),
                e.ravel(), n.ravel(), height)
            missing = np.zeros(e.size)
            missing[mid_indices] = mid_width * (mid_trace @ mask)
            z_lower = 30.0 - height
            z_upper = 115.0 - height
            usable = np.maximum(0, np.minimum(plane_length, z_upper) - z_lower)
            density = np.divide(2.2 * missing, usable, out=np.zeros_like(missing), where=usable>0).reshape(u.shape)
        plane_path, *_ = chords(boxes[0], yaw, shift, X + dx, Y + dy, E, N, height)
        dh = np.maximum(0, np.minimum(plane_path, z_upper) - z_lower)
        values = []
        for k in range(args.levels):
            h = z_lower + dh * (k+.5) / args.levels
            ee, nn = E + X / h, N + Y / h
            at = np.rad2deg(np.arctan2(np.hypot(ee, 1), nn))
            ap = np.rad2deg(np.arctan2(1, -ee))
            coords = (np.array([at, ap]) - 45) * q / 3 - .5
            values.append(map_coordinates(density, coords, order=1, mode="constant"))
        wt = area[use] * weights[use]
        for k, cap in enumerate(options):
            compensation = np.minimum(cap, values).mean(axis=0) * dh / 2.2
            signals[0,k].flat[ii] += (flux(L + compensation) - reference) * wt
            signals[1,k].flat[ii] += (flux(L - a + compensation) - reference) * wt
        signals[:,-1].reshape(2,-1)[:,ii] += reference * wt
    result=dict(box_ceiling=float(boxes[0][3]+shift[2]),uncapped_max=density.max(),limits=options,curves={})
    for blur in (1,2,3,'100h2'):
        totals=z.integrate(signals.reshape((-1,*u.shape)),q,blur)[:,data["row"],data["col"]].reshape(2,len(options)+1,-1)
        relative=totals[:,:-1]/totals[:,-1:]
        assert np.min(1.+relative)>0
        assert np.max(abs(relative[0,0]))<1.e-9
        blur_results={}
        for desc,deg,multiply in [('original',2,False),('product2',2,True),('product3',3,True),('product4',4,True)]:
            pairs=[]
            for matrix in relative:
                metrics=[refit(row,deg,multiply) for row in matrix]
                best=int(np.argmin([v['cost']for v in metrics]))
                pairs.append(dict(index=best,selected=options[best],fit=metrics[best],
                                   curve=[(v['cost'],v['peak'],v['rms'])for v in metrics]))
            base,air=pairs
            if desc=="original" and blur==2 and q==9 and args.order==3:
                expected=seeds["sites"][key][case]["bounds"]["None/any"]["binary_upper"]
                np.testing.assert_allclose(air["curve"][0][0]-base["curve"][0][0],expected,atol=1.e-6,rtol=0)
            delta=air['fit']['cost']-base['fit']['cost']
            uniform=air["curve"][0][0]-base["curve"][0][0]
            blur_results[desc]=dict(solid=base,air=air,delta=delta,no_compensation=uniform,
                                   fixed_difference=np.subtract(np.array(air['curve'])[:,0],np.array(base['curve'])[:,0]))
            if blur==2:
                print(key,case,desc,round(uniform,4),round(delta,5),round(air["selected"],3),round(air["fit"]["peak"],6),flush=True)
        result["curves"][str(blur)]=blur_results
        if blur==2:
            target=blur_results["product3"]
            for idx,tag in enumerate(["solid","air"]):
                frac=relative[idx,target[tag]["index"]]
                target[tag]["selected_fractional_signal"]=frac
                selected=refit(frac,3,True,True)
                target[tag]["calibration"]=selected["adjustment"]
                target[tag]["inner_cost"]=selected["inner"]
                target[tag]["outer_cost"]=selected["outer"]
            cancels=relative[1,0]/(1.+relative[1,0])
            result["efficiency"]=dict(maximum=cancels.max(),rms=np.sqrt(b@(cancels**2)/b.sum()))
    return result


def refit(frac,degree,multiply,full=False):
    # Fit both alternatives in the same count norm. A fitted efficiency multiplies the signal as well as the solid reference.
    uv=np.polynomial.polynomial.polyvander2d(data["e"],data["n"],[degree,degree])
    use=np.add.outer(np.arange(degree+1),np.arange(degree+1)).ravel()<=degree
    basis=uv[:,use]
    residual=np.sqrt(b)*frac-data["r"]
    X=(np.sqrt(b)*(1+frac if multiply else 1.))[:,None]*basis
    c,_,rank,_=np.linalg.lstsq(X,-residual,rcond=None)
    assert rank==X.shape[1]
    y=residual+z.mm(X,c)
    gain=z.mm(basis,c)
    assert np.isfinite(y).all() and np.isfinite(gain).all()
    assert np.max(abs(gain))<1.
    out=dict(cost=y@y,peak=np.max(abs(gain)),rms=np.sqrt(b@(gain**2)/b.sum()),coefficients=c)
    if full:
        inside=data["zen"]<=35
        out.update(adjustment=gain,inner=np.sum(y[inside]**2),outer=np.sum(y[~inside]**2))
    return out


if __name__=="__main__":
    answer=dict(plan=PLAN,mask_file=source.name,mask_sha256=reg.digest(source),q=q,detector_order=args.order,levels=args.levels,
           coverage="The identical spatial pattern, derived from the fitted mask, is available in both hypotheses at each cap. Peak is the largest absolute correction over the 750 selected bins. Inner and outer contributions are not validation sets. Each fit uses all bins.",
           units="vertical distance in metres, density g/cm3, capacity 0 to 0.5 above 2.2, angles in degrees",
           sites={})
    for key in args.sites:
        answer['sites'][key]={}
        for case in args.cases:
            answer['sites'][key][case]=one(key,case)
            save(args.out,answer)

