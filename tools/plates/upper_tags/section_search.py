"""Look for display crop reuse between the clean orange-arc background and nearby plates."""
import json

import numpy as np
from PIL import Image
from scipy.signal import fftconvolve

from panel_pairs import HERE, VIDEOS, SPOLETO, bandpass, corr, proxy, rgb

SOURCES = {
    "3460_a": (3460, [348,112,658,944]),
    "3570_c": (3570, [1052,321,1350,816]),
    "3570_d": (3570, [1362,321,1504,816]),
}


def resize(a, size):
    return np.asarray(Image.fromarray(a.astype(np.float32)).resize(size,Image.Resampling.BILINEAR),dtype=float)


def normalized_scores(src, patch):
    shape=patch.shape
    ones=np.ones(shape)
    shifted=patch-patch.mean()
    covariance=fftconvolve(src,shifted[::-1,::-1],mode="valid")
    sums=fftconvolve(src,ones,mode="valid")
    variance=fftconvolve(src*src,ones,mode="valid")-sums*sums/ones.size
    denom=np.sqrt(np.clip(variance,1e-10,None)*np.sum(shifted**2))
    return covariance/denom


def find_crop(template, source):
    hs,ws=source.shape
    xs=sorted(set(np.linspace(0.09,1.0,19)*ws//1))
    ys=sorted(set(np.linspace(0.12,1.0,19)*hs//1))
    candidates=[]
    # Fit location and extent to the upper part. The lower part never contributes.
    cut=.46
    for pw in map(int,xs):
        for ph in map(int,ys):
            if min(pw,ph)<10:
                continue
            stencil=resize(template,(pw,ph))
            row=round(ph*cut)
            scores=normalized_scores(source,stencil[:row])[:hs-ph+1,:]
            y,x=np.unravel_index(scores.argmax(),scores.shape)
            candidates.append((scores[y,x],int(x),int(y),pw,ph))
    ordered=sorted(candidates,reverse=True)[:5]
    local=set()
    for _,_,_,w,h in ordered:
        for ww in range(max(10,w-3),min(ws,w+3)+1):
            for hh in range(max(10,h-5),min(hs,h+5)+1):
                local.add((ww,hh))
    for pw,ph in sorted(local):
        stencil=resize(template,(pw,ph))
        row=round(ph*cut)
        scores=normalized_scores(source,stencil[:row])[:hs-ph+1,:]
        y,x=np.unravel_index(scores.argmax(),scores.shape)
        if scores[y,x]>ordered[0][0]:
            ordered[0]=(scores[y,x],int(x),int(y),pw,ph)
    take=[]
    for fit,x,y,w,h in ordered:
        sample=source[y:y+h,x:x+w]
        model=resize(template,(w,h))
        hold=slice(int(h*.56),h)
        take.append({"r_fit_upper":float(fit),"r_lower":corr(sample[hold],model[hold]),
                     "r_lower_bandpass":corr(bandpass(sample)[hold],bandpass(model)[hold]),
                     "source_compact_crop_xywh":[x,y,w,h]})
    return take


def load(second, bounds):
    frame=Image.open(VIDEOS/f"JUdocRQ7NyQ_{second}.000.png").convert("RGB")
    return proxy(np.asarray(frame.crop(bounds),dtype=float))


def main():
    target=proxy(rgb("3460_c"))
    result={"source":f"{SPOLETO}&t=3460s","target":"Clean panel 3460 (c) later reused as 3790 (h)",
            "method":"Search for an axis-aligned crop of 9–100% source width and 12–100% source height after compacting source to 120×240. Fit via upper 46% of the target. Test lower 44% separately. The same-raster control uses a (f) rendition of source (a); resize/interpolation may lose detail. Search can reject only straightforward crop reuse under the tested transforms.","tests":{}}
    for name,(second,bounds) in SOURCES.items():
        source=resize(load(second,bounds),(120,240))
        result["tests"][name]={"time_s":second,"source_box_native_xyxy":bounds,"fits":find_crop(target,source)}
    second,bounds=SOURCES["3460_a"]
    src=resize(load(second,bounds),(120,240))
    result["tests"]["known_parent_3460a_to_3790f"]={"time_s":second,"source_box_native_xyxy":bounds,"fits":find_crop(proxy(rgb("3790_f")),src)}
    result["tests"]["simulated_crop_positive"]={"time_s":second,"source_box_native_xyxy":bounds,"true_compact_crop_xywh":[38,59,49,141],
                                                   "fits":find_crop(src[59:200,38:87],src)}
    (HERE/"section_search.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
