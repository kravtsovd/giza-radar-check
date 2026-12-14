"""Register the plotted Spoleto frames and test the later orange overlay on its clean counterpart."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, gaussian_filter, map_coordinates
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
VIDEOS = HERE.parent / "khafre_multiview"
SPOLETO = "https://www.youtube.com/watch?v=JUdocRQ7NyQ"
BOUNDS = {
    "3460_a": (348, 112, 658, 944),
    "3460_b": (854, 112, 1164, 944),
    "3460_c": (1287, 103, 1586, 952),
    "3790_f": (280, 718, 428, 1046),
    "3790_g": (522, 718, 669, 1046),
    "3790_h": (728, 715, 869, 1048),
}
# Picked from 3790 alone. The clean plate never supplies the path or its thickness.
H_ARCS = [
    [(771,746),(795,747),(815,751),(824,756),(831,766),(832,780),(828,788),(814,797),(793,808),(771,816),(754,822)],
    [(833,806),(841,809),(846,816),(847,825),(844,833),(835,840),(822,847),(804,854),(784,863),(763,870),(750,875)],
    [(833,855),(841,861),(844,869),(843,875),(836,880),(829,886),(815,895),(795,902),(774,908),(751,911)],
    [(809,900),(820,903),(830,908),(834,916),(834,930),(829,940),(817,948),(804,955),(784,958),(755,957)],
    [(834,965),(844,970),(847,976),(846,985),(841,991),(832,998),(819,1006),(804,1009),(785,1013),(768,1015),(749,1016)],
]


def rgb(pane):
    second = pane.split("_")[0]
    path = VIDEOS / f"JUdocRQ7NyQ_{second}.000.png"
    return np.asarray(Image.open(path).convert("RGB").crop(BOUNDS[pane]), dtype=float)


def proxy(image):
    return image[:, :, 0] - image[:, :, 2]


def corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def bandpass(a):
    return gaussian_filter(a, 0.7) - gaussian_filter(a, 3)


def register(clean, reference, target_kind):
    """Estimate a screen-only map from the later resized raster to the earlier one."""
    field = proxy(reference)
    donor = proxy(clean)
    h, w = field.shape
    y, x = np.indices(field.shape, dtype=float)
    sy, sx = (donor.shape[0] - 1) / (h - 1), (donor.shape[1] - 1) / (w - 1)
    train = (y>=8) & (y<h*.48) & (x>=5) & (x<w-5)
    if target_kind == "h":
        train &= (x<w*.14) | (x>w*.88)
    if target_kind == "g":
        train &= np.logical_and.reduce([abs(x-c)>3 for c in [12,69,107,134]])

    def sample(plane, offsets, mask):
        dx, dy, ex, ey = offsets
        yi = (y[mask] + (y[mask] - h/2)*ey)*sy + dy
        xi = (x[mask] + (x[mask] - w/2)*ex)*sx + dx
        return map_coordinates(plane, [yi, xi], order=1, mode="nearest")

    def loss(offsets):
        residual = sample(donor, offsets, train)-field[train]
        return np.mean(np.minimum(residual**2, 40**2))

    fit = minimize(loss, np.zeros(4), method="Powell",
                   bounds=[(-5, 5), (-7, 7), (-.04, .04), (-.04, .04)],
                   options={"xtol": 1e-5, "ftol": 1e-7})
    result = np.stack([sample(plane, fit.x, np.s_[:, :]) for plane in clean.transpose(2, 0, 1)], axis=2)
    predicted=proxy(result)
    lower=(y>=h*.52)&(y<h-6)&(x>=5)&(x<w-5)
    no_large_residual = ~binary_dilation(np.abs(predicted-field)>36, iterations=1)
    check = lower & no_large_residual
    dx, dy, ex, ey = fit.x
    record = {
        "training_px": int(train.sum()),
        "lower_px": int(lower.sum()),
        "lower_r_all": corr(predicted[lower], field[lower]),
        "lower_r_excluding_large_residuals": corr(predicted[check], field[check]),
        "lower_fraction_after_residual_mask": float(check.sum()/lower.sum()),
        "lower_texture_r_excluding_large_residuals": corr(bandpass(predicted)[check], bandpass(field)[check]),
        "map_to_earlier_local_xy": {
            "offset": [float(dx - sx*w*ex/2), float(dy - sy*h*ey/2)],
            "scale": [float(sx*(1+ex)), float(sy*(1+ey))],
        },
    }
    if target_kind == "h":
        outer = lower & ((x<w*.14) | (x>w*.88))
        record["lower_outer_strip_px"] = int(outer.sum())
        record["lower_outer_strip_r"] = corr(predicted[outer], field[outer])
        record["lower_outer_strip_texture_r"] = corr(bandpass(predicted)[outer], bandpass(field)[outer])
    return record, result


def annotation(image, predicted):
    delta = image - predicted
    h, w = image.shape[:2]
    y, x = np.indices((h,w))
    mask = (delta[:,:,0]>31)&(delta[:,:,1]>9)&(delta[:,:,0]-delta[:,:,2]>37)
    return mask & (x>=19)&(x<=125)&(y>=22)&(y<=309)


def orange_test(underlying, mask):
    field = proxy(underlying)
    edge_y,edge_x = np.gradient(gaussian_filter(field, 1.05))
    texture = np.hypot(edge_y,edge_x)
    h = field.shape[0]
    # Compare identical shapes after one shared vertical shift across the panel.
    # Subtract each column's average so it cannot reward a bright vertical core.
    results = {}
    for name, given in [("relative_red", field), ("edge_strength", texture)]:
        values = given-given.mean(axis=0)
        row_scores = {}
        for region, rows in [("all", slice(None)), ("upper", slice(0,h//2)), ("lower",slice(h//2,h))]:
            weights=np.zeros_like(mask)
            weights[rows]=mask[rows]
            scores=[float(values[np.roll(weights,k,axis=0)].mean()) for k in range(h)]
            row_scores[region] = {"mask_pixels":int(weights.sum()), "rank":1+sum(s>=scores[0] for s in scores[1:]),
                                  "rank_base":h,"unshifted":scores[0],"best":max(scores),"best_shift_px":int(np.argmax(scores))}
        results[name]=row_scores
    return results


def arcs_mask(shape, width):
    ysize, xsize = shape
    x0, y0, _, _ = BOUNDS["3790_h"]
    bitmap = Image.new("1", (xsize, ysize), 0)
    draw = ImageDraw.Draw(bitmap)
    for arc in H_ARCS:
        draw.line([(x-x0,y-y0) for x,y in arc], fill=1, width=width, joint="curve")
    return np.asarray(bitmap, dtype=bool)


def digest(second):
    path=VIDEOS/f"JUdocRQ7NyQ_{second}.000.png"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    comparisons = {}
    for early, later in [("3460_a","3790_f"), ("3460_b","3790_g"), ("3460_c","3790_h"),
                         ("3460_a","3460_b")]:
        a,b=rgb(early),rgb(later)
        fit, predicted=register(a,b,later[-1])
        comparisons[f"{early}__{later}"]=fit
        if later=="3790_h":
            mask=annotation(b,predicted)
            comparisons["orange_h_on_registered_clean_c"]={
                f"width_{width}_px":orange_test(predicted, arcs_mask(mask.shape,width)) for width in (1,3,5)
            }
            a=np.clip(predicted,0,255).astype(np.uint8)
            b=b.astype(np.uint8)
            orange=np.zeros_like(a)
            orange[mask]=[255,177,87]
            canvas=np.concatenate([a,b,orange],axis=1)
            Image.fromarray(canvas).resize((canvas.shape[1]*2,canvas.shape[0]*2),Image.Resampling.NEAREST).save(HERE/"h_clean_ink_check.png")

    register_file={
        "sources":[{"time_s":second,"source":f"{SPOLETO}&t={second}s","frame_px":[1920,1080],"sha256":digest(second)} for second in (3460,3790)],
        "bounds_xyxy_native_image_px": BOUNDS,
        "fit_note":"Fit an axis-aligned scale/translation using the top part of the smaller displayed panel. For h only the outer edges of the top part train the fit. The lower part is a check. Exclude frame edges and report also the result of discarding large residuals from the overlays.",
        "orange_note":"The contact sheet shows warm positive residuals against the clean crop. The separate test uses a manually traced route read from the annotated figure alone, broadened to 1, 3, and 5 screen pixels. Its vertical-shift rank is descriptive.",
        "orange_arc_polyline_points_full_frame_px":H_ARCS,
        "orange_polyline_picking_tolerance_px":3,
        "comparisons":comparisons,
    }
    (HERE/"panel_pairs.json").write_text(json.dumps(register_file,indent=2)+"\n")


if __name__=="__main__":
    main()
