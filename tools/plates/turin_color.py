"""Register Khafre details and audit a displayed color order in the Turin slide recording.

Source https://www.youtube.com/watch?v=fVsOidEbDYI&t=162s . Keep 1920 by 1080
PNG frames named by full seconds, e.g. 0162.png. No exported source media here.
The locations were chosen by inspecting the slides. Numerical sampling supplements
the annotations and cannot infer material composition or the underlying radar variable.
"""
import json
import argparse
import hashlib
from scipy.stats import kendalltau, spearmanr
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize
from scipy.signal import correlate

FRAMES=None
OUT=Path(__file__).with_name('turin_color.json')
PAIRS = {
    (162, 165): ((1.36, 1.40, -691, -272), (805, 1160, 1220, 1270, 1390, 1420), (260, 355, 480, 590, 705, 825, 910), 30),
    (165, 171): ((1, 1, -140, -24), (565, 745, 865, 892, 930, 977, 1004, 1070, 1175), (75, 145, 225, 340, 460, 585, 710, 800, 880, 965), 26),
    (171, 175): ((.953, .953, 68, 25), (435, 625, 730, 762, 812, 860, 960, 1127, 1225), (70, 145, 206, 320, 465, 580, 715, 820, 920, 995), 15),
    (175, 178): ((1, 1, 0, 0), (430, 650, 760, 792, 827, 871, 1025, 1145), (75, 180, 255, 440, 525, 605, 720, 835, 960), 10),
    (175, 181): ((1.032, 1.032, 210, -2), (727, 765, 793, 820, 847, 872, 897, 929), (75, 175, 245, 365, 420, 660, 740, 830, 970), 16),
}


@lru_cache(maxsize=4)
def rgb(second):
    with Image.open(FRAMES / f"{second:04d}.png") as source:
        assert source.size == (1920, 1080)
        return np.asarray(source.convert("RGB"), dtype=np.float32)


@lru_cache(maxsize=4)
def edges(second):
    pixels = rgb(second)
    dx = gaussian_filter(pixels, (1.4, 1.4, 0), order=(0, 1, 0))
    dy = gaussian_filter(pixels, (1.4, 1.4, 0), order=(1, 0, 0))
    return np.sqrt((dx * dx + dy * dy).sum(axis=2))


def patch_match(a, b, x, y, model, radius, half=18):
    sx, sy, bx, by = model
    px, py = np.rint((sx*x + bx, sy*y + by)).astype(int)
    block_half = half + radius
    if not (block_half <= px < b.shape[1] - block_half and block_half <= py < b.shape[0] - block_half):
        return None
    oy, ox = np.mgrid[-half:half+1, -half:half+1]
    template = map_coordinates(a, [y + oy/sy, x + ox/sx], order=1)
    if template.std() < 1.2:
        return None
    template -= template.mean()
    area = b[py-block_half:py+block_half+1, px-block_half:px+block_half+1]
    ones = np.ones_like(template)
    sums = correlate(area, ones, mode="valid")
    denom = correlate(area**2, ones, mode="valid") - sums**2 / template.size
    denom = np.sqrt(np.maximum(denom, 1e-6) * np.sum(template**2))
    score = np.clip(correlate(area, template, mode="valid") / denom, -1, 1)
    iy, ix = np.unravel_index(score.argmax(), score.shape)
    return [x, y, px + ix - radius, py + iy - radius, score[iy, ix]]


def fit_xy(points):
    x, y, u, v, _ = points.T
    sx, bx = np.polyfit(x, u, 1)
    sy, by = np.polyfit(y, v, 1)
    return np.array([sx, sy, bx, by])


def distances(points, model):
    return np.linalg.norm(points[:, 2:4] - (points[:, :2]*model[:2] + model[2:]), axis=1)


def measure(pair, setup):
    seed, xs, ys, radius = setup
    a, b = [edges(second) for second in pair]
    matches = [patch_match(a, b, x, y, seed, radius) for y in ys for x in xs]
    candidates = np.asarray([m for m in matches if m is not None and m[4] >= 0.30])
    if len(candidates) < 6:
        raise ValueError(f"Too few edge matches for {pair}: {len(candidates)}")
    # Exclude every third eligible patch from the fit. Nearby patches may overlap.
    fit = np.arange(len(candidates)) % 3 != 1
    training, holdout = candidates[fit], candidates[~fit]
    rng = np.random.default_rng(20261212)
    best = np.zeros(len(training), dtype=bool)
    for _ in range(600):
        points = training[rng.choice(len(training), 3, replace=False)]
        if np.ptp(points[:, 0]) < 45 or np.ptp(points[:, 1]) < 45:
            continue
        model = fit_xy(points)
        if not np.all(np.abs(model[:2] / seed[:2] - 1) < 0.08):
            continue
        inliers = distances(training, model) <= 4
        if inliers.sum() > best.sum():
            best = inliers
    model = fit_xy(training[best])
    verified = distances(holdout, model) <= 4
    distances_test=distances(holdout,model)
    return model,dict(source_target=list(pair),parameters=model.round(6).tolist(),
            eligible=len(candidates),fit_count=len(training),fit_near=int(best.sum()),
            test_count=len(holdout),test_near=int(verified.sum()),
            median_distance_within_limit_px=round(float(np.median(distances_test[verified])),4),
            median_all_px=round(float(np.median(distances_test)),4),
            median_gradient_match=round(float(np.median(holdout[verified,4])),6),
            held_out_points=holdout.round(5).tolist())


def measure_sphinx_inset():
    """Compare the enlarged 03:10 panel with the upper left strip in frame 0190."""
    image = rgb(190)
    smoothed = gaussian_filter(image, (3, 3, 0))
    yy, xx = np.mgrid[40:140, 310:382]
    source = image[yy, xx].astype(float)
    holdout = yy % 3 == 1

    def channel_correlation(parameters, mask):
        sx, sy, center_x, center_y = parameters
        out_y = (yy[mask] - 90) * sy + center_y
        out_x = (xx[mask] - 346) * sx + center_x
        target = np.stack([
            map_coordinates(smoothed[:, :, c], [out_y, out_x], order=1)
            for c in range(3)
        ], axis=1)
        return np.diag(np.corrcoef(source[mask].T, target.T)[:3, 3:])

    result = minimize(
        lambda model: 1 - channel_correlation(model, ~holdout).mean(),
        [6.86, 6.86, 1474, 535],
        method="Powell",
        bounds=((6.68, 7.16), (6.68, 7.16), (1460, 1500), (510, 560)),
        options={"xtol": 1e-4},
    )
    assert result.success
    sx, sy, cx, cy = result.x
    test = channel_correlation(result.x, holdout)
    control = channel_correlation(result.x + [0, 0, 15, 0], holdout)
    return dict(model=[round(float(v),6) for v in [sx,sy,cx-346*sx,cy-90*sy]],test=test.round(5).tolist(),
        moved_15px=control.round(5).tolist(),n=int(holdout.sum()))


BLACK_X, WHITE_X = 1344.0, 1598.0
ZERO_Y, MAX_Y = 712.0, 490.0

# Centers of the white trace, at selected x columns in frame 0170.png.
# Use the five drawn control centers where their handles obscure the trace.
TRACE = np.array([
    (1344, 712), (1408, 712), (1416, 688), (1424, 656.5),
    (1432, 619), (1440, 580), (1448, 544), (1456, 514.5),
    (1464, 495), (1471, 490), (1476, 495), (1484, 513.5),
    (1492, 542.5), (1500, 579), (1508, 618), (1516, 655),
    (1524, 687), (1534, 712), (1598, 712),
])
INPUT = (TRACE[:, 0] - BLACK_X) / (WHITE_X - BLACK_X)
OUTPUT = (ZERO_Y - TRACE[:, 1]) / (ZERO_Y - MAX_Y)


def screen_red(input_red):
    """Evaluate a linear interpolation of the measured UI trace (unit scale)."""
    return np.interp(input_red, INPUT, OUTPUT)


def preimage(output_red):
    """Give all intervals of input for the requested UI output in [0, 1]."""
    intervals = []
    for x0, x1, y0, y1 in zip(INPUT[:-1], INPUT[1:], OUTPUT[:-1], OUTPUT[1:]):
        if not min(y0, y1) <= output_red <= max(y0, y1):
            continue
        if y0 == y1:
            left, right = x0, x1
        else:
            left = right = x0 + (output_red - y0) * (x1 - x0) / (y1 - y0)
        if intervals and np.isclose(intervals[-1][1], left, atol=1e-10, rtol=0):
            intervals[-1] = (intervals[-1][0], right)
        else:
            intervals.append((left, right))
    return intervals


def follow(samples,models,radius):
    # propagate the same sites without selecting by brightness in the later images.
    out={}
    for second in (162,165,171,175,181):
        frame=rgb(second)
        pts=np.rint(samples).astype(int)
        values=[]
        for x,y in pts:
            a=frame[y-radius:y+radius+1,x-radius:x+radius+1]
            assert a.shape[:2]==(2*radius+1,2*radius+1)
            values.append(np.median(a,axis=(0,1)))
        cols=np.asarray(values)
        weighted=(cols*np.array([.2126,.7152,.0722])).sum(axis=1)
        out[second]=(pts,cols,weighted)
        if second==181:break
        m=models[second,{162:165,165:171,171:175,175:181}[second]]
        samples=samples*m[:2]+m[2:]
    return out


def order(models):
    pair=follow(np.array([[1160,355],[1220,480],[1220,825],[1220,910]],float),models,4)
    examples={str(k):dict(xy=x.tolist(),rgb=y.astype(int).tolist(),luma=z.round(3).tolist()) for k,(x,y,z) in pair.items()}
    # Check a grid inside the green strip, including any overlaid symbols. Each patch has disjoint pixels in the first view.
    y,x=np.mgrid[318:902:22,1120:1284:17]
    positions=np.stack((x.ravel(),y.ravel()),axis=1)
    first=follow(positions,models,4)
    last=first[181][0]
    use=(last[:,0]>=949)&(last[:,0]<1193)&(last[:,1]>=38)&(last[:,1]<1048)
    sub=positions[use]
    results=[]
    for radius in [2,4,7]:
        data=follow(sub,models,radius)
        for a,b in [(162,165),(165,171),(171,175),(175,181),(162,181)]:
            u,v=data[a][2],data[b][2]
            i,j=np.triu_indices(len(u),1)
            p,q=u[i]-u[j],v[i]-v[j]
            strong=(abs(p)>=15)&(abs(q)>=15)
            flip=(p*q<0)
            test=strong&flip
            results.append(dict(patch_side_px=2*radius+1,frames=[a,b],points=len(u),pairs=len(p),
                reversed=int(flip.sum()),clear_pairs=int(strong.sum()),clear_reversed=int(test.sum()),
                rho=round(float(spearmanr(u,v).statistic),5),tau=round(float(kendalltau(u,v).statistic),5)))
    return examples,sub.tolist(),results


def audit():
    models={}
    fits=[]
    for pair,parameters in PAIRS.items():
        m,info=measure(pair,parameters)
        models[pair]=m
        fits.append(info)
    samples,points,order_results=order(models)
    assert len(points)>70 and np.allclose(screen_red((INPUT[0],INPUT[1],INPUT[9],INPUT[-2],INPUT[-1])),[0,0,1,0,0])
    used=sorted(set([t for pair in PAIRS for t in pair]+[170,190]))
    return dict(input='https://www.youtube.com/watch?v=fVsOidEbDYI&t=162s',unit='pixel in the 1920 by 1080 image, right and down',
       pixel_digests={str(t):hashlib.sha256(rgb(t).astype('uint8').tobytes()).hexdigest() for t in used},
       parameters=['x scale','y scale','x offset','y offset'],points=['x','y','matched x','matched y','edge correlation'],
       fitting='Match 37 by 37 gradient patches, keep correlations at least 0.30. Skip every third eligible match in fitting. Near means at most four pixels.',
       registration=fits,red_trace_170=TRACE.tolist(),red_half_input_intervals=preimage(.5),
       example_patches=samples,grid_source_xy=points,order=order_results,zoom_190=measure_sphinx_inset(),
       method='Median of each display channel, weighted by 0.2126, 0.7152, 0.0722. Clear pairs differ by at least 15 code units in both views.',
       observations=['The red trace is read from a photo editor. Its inverse has two branches at mid-scale. Other channels also change.',
       'This compares displayed values through transformations. No inference about the upstream numerical color table or the substance below Khafre follows.',
       'Geometric test sites are fit-excluded after a matching filter. Nearby windows may overlap. Pair counts share sites and are descriptive.'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frames',type=Path,required=True)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    FRAMES=a.frames
    v=audit()
    if a.check:
        assert json.loads(OUT.read_text())==json.loads(json.dumps(v))
    else:
        with OUT.open('x') as f:f.write(json.dumps(v,indent=1,allow_nan=False)+'\n')
    for q in v['order']:
        if q['patch_side_px']==9:print(q['frames'],q['points'],q['clear_reversed'],q['clear_pairs'],q['rho'])

