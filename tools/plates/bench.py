"""Read the water tray example from two public video frames.

https://www.youtube.com/watch?v=JUdocRQ7NyQ&t=2529s
This is a check on a literal reading of the slides, not the original movie.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
PLAN = HERE / "bench_plan.json"
MARKS = HERE / "bench_landmarks.json"


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def read_frame(directory, spec):
    path = directory / spec["file"]
    if digest(path) != spec["sha256"]:
        raise ValueError(f"Check your frame extraction for {path.name}")
    with Image.open(path) as image:
        return np.array(image.convert("RGB"), dtype=float)


def axis(ticks_px, tick_unit, bounds):
    # analysis Read labels independently of the image texture.
    assert min(np.diff(ticks_px)) > 0
    x = np.arange(1, len(ticks_px)+1) * tick_unit
    step, zero = np.polyfit(x, ticks_px, 1)
    ends = (np.array(bounds) - zero) / step
    return dict(step_screen_px=step, zero_screen_px=zero,
                ticks_worst_error_screen_px=max(abs(ticks_px - (zero + x*step))),
                extrapolated_limits=ends.tolist(), length=float(np.diff(ends)[0]),
                two_pixel_tolerance=2/step)


def pearson(x, y):
    x, y = np.ravel(x), np.ravel(y)
    a, b = x - x.mean(), y - y.mean()
    return float(np.sum(a*b) / np.sqrt(np.sum(a*a)*np.sum(b*b)))


def registered(data, output_y, info):
    ref, dst = info["right_minus_left"], info["overlay"]
    left, top, right, bottom = np.array(dst) - np.tile(ref, 2)
    yy, xx = np.indices(data.shape)
    x = left + (xx+.5)*(right-left)/data.shape[1]
    y = top + (yy+.5)*(bottom-top)/data.shape[0]
    limits = np.array([left, top, right, bottom])
    name = info["box_interiors_left"]
    boxes = {}
    for kind in ["blocks","openings","legs","between_legs"]:
        masks = []
        for x1, y1, x2, y2 in name[kind]:
            m = (x >= x1) & (x < x2) & (y >= y1) & (y < y2)
            masks.append(m)
        masks.append(np.logical_or.reduce(masks))
        boxes[kind] = [None if not m.any() else dict(n_px=int(m.sum()), mean=data[m].mean(),
            p90=np.quantile(data[m],.9), covered_fraction=float(m.mean())) for m in masks]
    def go(a):
        return float(top+(bottom-top)*(a+.5)/data.shape[0])
    return dict(overlay_in_photo=limits.tolist(), main_band_photo_y=go(output_y),
                landmark_centerlines=info["features"], interior_windows=boxes,
                note="Masks extend only to the overlap. Blank support values are outside the crop. These statistics are descriptive. Only the range plot is actually overlaid.")


def display(shot, spec, panel):
    x1, y1, x2, y2 = spec["field_xyxy"][panel]
    bx = spec["bar_x"][panel]
    bar = np.median(shot[y1+2:y2-2, bx-2:bx+3],axis=1)
    observation = shot[y1:y2,x1:x2]
    residual, ind = cKDTree(bar).query(observation, workers=1)
    approx = spec["maximum_bar"] * (1 - ind/(len(bar)-1))
    # Extend the nearest safe row/column through the thin black outline.
    approx[:2], approx[-2:] = approx[2], approx[-3]
    approx[:, :2], approx[:, -2:] = approx[:, 2:3], approx[:, -3:-2]
    return approx,dict(bar_rgb_norm_error_percentiles=np.percentile(residual,[50,90,95]).tolist(),
               ceiling_fraction=np.mean(ind < 3), floor_fraction=np.mean(ind >= len(bar)-3),
               above_120_fraction=np.mean(approx >= 120))


def symmetry(im, center):
    # Equal offsets from zero frequency. Keep both y halves at common x.
    ys = np.arange(0,im.shape[0])
    j = int(round(2*center)) - ys
    keep = (ys >= 2) & (j < im.shape[0]-2) & (j-ys > 4)
    a, b = im[ys[keep],2:-2], im[j[keep],2:-2]
    return dict(screen_center_y_index=center, pairs=int(len(a)),
        reflected_pixel_r=pearson(a,b), relative_L1=np.abs(a-b).sum()/(a+b).sum(),
        mean_absolute_bar_difference=np.abs(a-b).mean(),
        mean_profile_r=pearson(a.mean(axis=1),b.mean(axis=1)))


def band(arr, origin, xaxis, yaxis):
    y = (origin[1]+np.arange(len(arr))+.5-yaxis["zero_screen_px"])/yaxis["step_screen_px"]
    x = (origin[0]+np.arange(arr.shape[1])+.5-xaxis["zero_screen_px"])/xaxis["step_screen_px"]
    stats = {}
    for label, f in [("mean",arr.mean(axis=1)),("top_quartile_mean",
                   np.sort(arr,axis=1)[:, -int(np.ceil(.25*arr.shape[1])):].mean(axis=1)),
                   ("fraction_ge120",(arr>=120).mean(axis=1))]:
        iy = int(np.argmax(np.where((y>=180)&(y<=420), f, -np.inf)))
        if label=="mean":
            main = iy
        profile = arr[iy-3:iy+4].mean(axis=0)
        hits, properties = find_peaks(profile, prominence=20, distance=10)
        spectrum = power(profile, windowed=True)
        stats[label]=dict(plot_index=iy,screen_y=int(iy+origin[1]),
            height_label=y[iy], score=f[iy], half_max_consecutive_label_width=connected_width(f,iy)/yaxis["step_screen_px"],
            x_peaks=x[hits].round(1).tolist(), x_peak_height=profile[hits].round(1).tolist(),
            median_dx_label=np.median(np.diff(x[hits])) if len(hits)>1 else None,
            x_spectrum_cycles=summarize(spectrum,1,70), x_repeated_cycles=summarize(spectrum,10,70))
    return stats, main


def connected_width(f, i):
    hi = lo = int(i)
    while hi+1<len(f) and f[hi+1] >= f[i]/2:
        hi += 1
    while lo>0 and f[lo-1] >= f[i]/2:
        lo -= 1
    return hi-lo+1


def power(series, windowed):
    signal=series-np.mean(series,axis=-1,keepdims=True)
    if windowed:
        signal=signal*np.hanning(signal.shape[-1])
    spec=np.square(np.abs(np.fft.rfft(signal,axis=-1)))
    return spec if signal.ndim==1 else np.mean(spec,axis=0)


def summarize(p, low=10, high=200):
    a, b = max(1,low), min(len(p),high+1)
    peaks = find_peaks(p)[0]
    peaks = peaks[(peaks>=a)&(peaks<b)]
    peaks = np.unique(np.r_[peaks, a+np.argmax(p[a:b])])
    peaks = peaks[np.argsort(-p[peaks])][:7]
    return dict(selected_band=[a,b-1], fraction_power=p[a:b].sum()/p[1:].sum(),
        peak_cycle_and_fraction=[(int(k),round(float(p[k]/p[a:b].sum()),6)) for k in peaks])


def resample(x, n):
    return np.interp((np.arange(n)+.5)/n,(np.arange(len(x))+.5)/len(x),x)


def spectral_tests(pixels, fields, rbox):
    x1,y1,x2,y2=rbox
    lum=np.einsum('...j,j->...', pixels[y1+2:y2-2,x1+2:x2-2], np.array([.2126,.7152,.0722]))
    inputs = dict(luminance=lum, vertical_gradient=np.gradient(lum,axis=0),
       horizontal_gradient=np.gradient(lum,axis=1), gradient_norm=np.hypot(*np.gradient(lum)))
    yprof=[a.mean(axis=1) for a in fields]
    spectra={}
    for name,data in inputs.items():
        p=power(data,True)
        amplitude = np.sqrt(p)
        amplitude[0]=0
        full=np.fft.fftshift(np.abs(np.fft.fft(np.fft.irfft(amplitude,n=data.shape[1]))))
        stats=dict(full_cycle_band=summarize(p,1,200),interior_cycles=summarize(p),
            without_taper=summarize(power(data,False)), sampled_times=data.shape[1],
            comparisons={})
        for axis,profile in enumerate(yprof):
            dst = stats["comparisons"][str(axis)]={}
            for form,a in [("one_side",amplitude),("two_sides_centered",full),
                           ("two_sides_edge",np.fft.ifftshift(full))]:
                q=resample(a,len(profile))
                dst[form]=dict(forward_r=pearson(q,profile), flipped_r=pearson(q[::-1],profile))
        spectra[name]=stats
    return spectra


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=HERE/"bench_results.json")
    args=parser.parse_args()
    plan=json.loads(PLAN.read_text())
    landmarks=json.loads(MARKS.read_text())
    ins,outs=plan["input"],plan["output"]
    first=read_frame(args.images,ins)
    second=read_frame(args.images,outs)
    fields,err=zip(*(display(second,outs,j) for j in range(2)))
    result=dict(plan_sha256=digest(PLAN),landmarks_sha256=digest(MARKS),source=plan["speech"],
                limits=plan["scope"], panels={})
    for j,name in enumerate(["range","azimuth"]):
        rbox=ins["raw_rgb_bounds_xyxy"][j]
        obox=outs["field_xyxy"][j]
        xaxis=axis(outs["x_px"][j],outs["x_unit_tick"],obox[0::2])
        yaxis=axis(outs["y_px"][j],outs["y_unit_tick"],obox[1::2])
        bands,iy=band(fields[j],obox,xaxis,yaxis)
        center=(fields[j].shape[0]-1)/2
        entry=dict(input_time=axis(ins["raw_x_px"][j],100,rbox[0::2]),
              input_space=axis(ins["raw_y_px"][j],ins["raw_vertical_unit_ticks"][j],rbox[1::2]),
              output_space=xaxis,output_height=yaxis,bar_fit=err[j],
              bands=bands,screen_symmetry=[symmetry(fields[j],center+offset/2)
                    for offset in [0,-4,-3,-2,-1,1,2,3,4]],
              raw_display_power=spectral_tests(first,fields,rbox))
        if j==0:
            entry["photographic_overlay"]=registered(fields[j],iy,landmarks)
        result["panels"][name]=entry
    result["cross_profile_r"]=pearson(fields[0].mean(axis=1),fields[1].mean(axis=1))
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for name,e in result["panels"].items():
        b=e["bands"]["mean"]
        print(name,[round(e[k]["length"],2) for k in ["input_time","input_space","output_space","output_height"]],
             round(b["height_label"],1),round(b["median_dx_label"],1),
             round(e["screen_symmetry"][0]["reflected_pixel_r"],3))
    print(digest(args.out))


if __name__=="__main__":
    main()
