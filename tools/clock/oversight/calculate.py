#!/usr/bin/env python3
"""Independent light audit of published #33 tables and measured track arrays."""

import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

ROOT = Path.cwd()
WORK = ROOT / "independent_work"
CLOCK = Path(__file__).resolve().parent.parent
BLOCKS = (("20240916",100000),("20241004",100000),("20240916",216384),("20241004",216384))
KNOWN = ("port","interior","survey")
VARIANTS = ("default","no_ellipse_gate","injection","shuffle")


def read(path):
    return json.loads(path.read_text())


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def stem(day,first,label="image"):
    return f"{day}_{first}_{label}"


def model_summary(records, variant):
    rows = [r["cases"][variant] for r in records]
    return {
        "n": len(rows),
        "nonzero": sum(r["score"]>0 for r in rows),
        "spatial_passes": sum(r["spatial_rivals"]==0 for r in rows),
        "depth_passes": sum(r["depth_rivals"]<=1 for r in rows),
        "joint_passes": [p["id"] for p,r in zip(records,rows) if r["passed"]],
        "wrong_global_peak_gt_2m_away": sum(
            r["global_height_m"] is not None and abs(r["global_height_m"]-p["height"])>2
            for p,r in zip(records,rows)
        ),
    }


def winning_rows(score):
    rows=[]
    for record in score["records"]:
        for name,case in record["cases"].items():
            if not case["passed"] or name=="injection":
                continue
            depth_index=min(range(len(case["depth_heights_m"])),
                            key=lambda i:abs(case["depth_heights_m"][i]-record["height"]))
            rivals=sorted((value for i,value in enumerate(case["depth_scores"]) if i!=depth_index),
                          reverse=True)
            rows.append({
                "group":record["group"],"id":record["id"],"height_m":record["height"],
                "variant":name,
                "score":case["score"],"depth_rivals":case["depth_rivals"],
                "rival_max":case["rival_max"],"second_best_other_depth_score":rivals[1],
                "global_height_m":case["global_height_m"],"global_score":case["global_score"],
                "spatial_max":max(case["shifted"]),
                "shallow_partner_height_m": (
                    case["depth_nominal_m"]+record["height"]-case["partner_sample_m"]
                    if "partner_sample_m" in case else None
                ),
                "shallow_partner_score":case.get("partner_score"),
                "margin_over_partner":(
                    case["score"]-case["partner_score"] if "partner_score" in case else None
                ),
            })
    return rows


def geom_median_batch(values):
    # Independent batched Weiszfeld implementation with a single convergence test
    # per time pair. Only 10 two-component data points enter each fit.
    estimate = np.median(values,axis=1)
    active=np.ones(len(values),dtype=bool)
    for _ in range(200):
        delta=np.linalg.norm(values-estimate[:,None,:],axis=2)
        close=(delta<1e-9)
        has=close.any(axis=1)&active
        if has.any():
            estimate[has]=values[has,close[has].argmax(axis=1)]
        active &= ~has
        chosen=values[active]
        if not len(chosen):
            break
        w=1/delta[active]
        new=(chosen*w[:,:,None]).sum(axis=1)/w.sum(axis=1)[:,None]
        moved=np.linalg.norm(new-estimate[active],axis=1)
        estimate[active]=new
        active[active]=moved>=1e-9
    return estimate


def rms(v):
    return np.sqrt(np.mean(np.sum(v*v,axis=-1),axis=-1))


def tracks_metrics(score, tag):
    local=WORK/(tag+"_tracks.npz")
    tracks=read(WORK/(tag+"_tracks.json"))
    assert hash_file(local)==tracks["npz"]==score["data"]
    with np.load(local,allow_pickle=False) as file:
        mat=file["values"][:,file["index"],:3].astype(float)
    reference=mat[:,-40:,:2].reshape(len(mat),2,2,10,2)
    offsets=np.stack([mean_of_arc_medians(a) for a in reference.transpose(1,0,2,3,4)])
    np.testing.assert_allclose(np.sqrt((offsets**2).mean(axis=1)),score["offset_rms_px"],rtol=1e-9,atol=1e-9)
    rows=score["location_info"]["rows"]
    points=mat[:,:-40].reshape(len(mat),len(rows),15,3).transpose(1,2,0,3)
    rg_az=np.asarray(tracks["meta"]["spacing_range_az_m"])
    report={}
    for i,row in enumerate(rows):
        if row["shift"] or row["group"] not in KNOWN:
            continue
        reg=int(row["group"]=="survey")
        raw=points[i,:,:,:2]
        y=(raw-offsets[reg][None,:,:])*rg_az
        scale=rms(y)
        dc=np.linalg.norm(np.mean(y,axis=1),axis=1)
        centered=rms(y-np.mean(y,axis=1,keepdims=True))
        report[(row["group"],row["id"])]={
            "post_arc_center_vector_rms_mm":1e3*float(scale[7]),
            "post_arc_center_demeaned_vector_rms_mm":1e3*float(centered[7]),
            "center_mean_vector_over_rms":float(dc[7]/scale[7]),
            "mean_arc_vector_rms_mm":1e3*float(rms(offsets[reg]*rg_az)),
            "pre_arc_center_vector_rms_mm":1e3*float(rms(raw[7]*rg_az)),
            "post_track_injection_center_radius_mm":3e3*float(scale[7]),
            "post_track_injection_radius_minmax_in_stencil_mm":(3e3*np.array([scale.min(),scale.max()])).tolist(),
            "measured_center_median_coherence":float(np.median(points[i,7,:,2])),
        }
    return {group:{name:v for (g,name),v in report.items() if g==group} for group in KNOWN}


def mean_of_arc_medians(a):
    return (geom_median_batch(a[:,0])+geom_median_batch(a[:,1]))/2


def point_geometry(score, meta, reg):
    rows=score["location_info"]["rows"]
    pts=score["location_info"]["positions"]
    da=meta["spacing_range_az_m"][1]
    dr=meta["spacing_range_az_m"][0]
    bw=500e6 if score["day"]=="20240916" else 600e6
    incidence=math.asin(299792458.0/(2*bw*dr))
    leg=reg["max_whole_mid_px"]
    result=[]
    for i,row in enumerate(rows):
        if row["shift"]!=0 or row["group"] not in KNOWN:
            continue
        center=pts[i][7]
        control_centers=[pts[j][7] for j in range(i+1,i+5)]
        index=[f["id"] for f in rows[i:i+5]]
        assert len(set(index))==1
        def overlaps(c,h,w):
            delta=[abs(x-y) for x,y in zip(center,c)]
            return max(0,h-delta[0])*max(0,w-delta[1])/(h*w)
        result.append({
            "group":row["group"],"id":row["id"],
            "control_2d_center_spacing_image_m":[math.hypot((c[0]-center[0])*da,(c[1]-center[1])*dr) for c in control_centers],
            "same_index_center_control_count":sum(c==center for c in control_centers),
            "control_support_overlap_fraction":[overlaps(c,128,128) for c in control_centers],
            "control_residual_core_overlap_fraction":[overlaps(c,24,32) for c in control_centers],
            "stencil_unique_pixel_count":len({tuple(c) for c in pts[i]}),
            "nearest_neighbor_core_overlap_fraction":[overlaps(c,24,32) for c in (pts[i][6],pts[i][8])],
            "surface_minus_target_m":row["height"]-row["target_m"],
            "direct_target_vs_surface_horizontal_range_delta_m":(row["height"]-row["target_m"])/math.tan(incidence),
        })
    return {
        "incidence_deg_derived_from_bandwidth_and_ground_range_sample":math.degrees(incidence),
        "core_az_range_extent_m":[24*da,32*dr],
        "support_az_range_extent_m":[128*da,128*dr],
        "source_100x_registration_grid_range_az_mm":[10*dr,10*da],
        "projection_only_max_whole_vs_mid_px":leg,
        "rows":result,
    }


def run():
    out={"blocks":[],"alternatives":{}}
    registration=read(CLOCK/"independent_registration.json")
    for i,(day,first) in enumerate(BLOCKS):
        tag=stem(day,first)
        score_path=WORK/(tag+"_score.json")
        image_file=WORK/(tag+".json")
        score=read(score_path)
        image=read(image_file)
        track=read(WORK/(tag+"_tracks.json"))
        meta=track["meta"]
        assert registration["blocks"][i]["day"]==day and registration["blocks"][i]["start"]==first
        assert score["shift_pass"] and track["control"]["ok"] and track["first_measured_control"]["ok"]
        stats={}
        for g in KNOWN:
            records=[r for r in score["records"] if r["group"]==g]
            stats[g]={k:model_summary(records,k) for k in VARIANTS}
        limit=score["angular_limit_m"]
        mask=meta["mask"]; separation=meta["separation"]
        row={
            "block":tag,"score_filename":score_path.name,"score_sha256":hash_file(score_path),
            "statistic_check_max_abs":score["checks"]["max_abs"],
            "image_check":image["test"],"angular_limit_from_surface_m":limit,
            "single_vs_double_amp_sf_ratio_range":image["amp_sf"][1]/image["amp_sf"][0],
            "raw_shift_rms_m":track["raw_shift_rms_m"],"patch_complex_coherence_quantiles":track["coherence_quantiles"],
            "score_summary":stats,"isolated_non_injection_passes":winning_rows(score),
            "soft_threshold_distance": known_margin(score),
            "mask_and_overlap": {
                "bins":mask,"pair_separation_bins":separation,
                "overlap_fraction":1-separation/mask,
                "adjacent_pair_shared_bins_fraction_of_mask":1-1/mask,
                "rectangular_average_difference_gain_upper_bound_for_bounded_per_bin_motion":2*separation/mask,
                "model_limit":"Assumes equal-weight linear temporal-bin averages of translation. Not a bound on a coherent SAR scene, scattering phase, or a physical displacement measurement."
            },
            "geometry":point_geometry(score,meta,registration["blocks"][i]),
            "forensic_track_statistics":tracks_metrics(score,tag),
        }
        out["blocks"].append(row)
        for suffix in ("path","once"):
            alt_path=WORK/(stem(day,first,suffix)+"_score.json")
            if not alt_path.exists():
                continue
            alt=read(alt_path)
            row2=alternate_comparison(score,alt)
            row2["score_sha256"]=hash_file(alt_path)
            row2["score_filename"]=alt_path.name
            if suffix=="once":
                row2["source_image_once_vs_twice_normalized"]=image["normalized"]["relative"]
            out["alternatives"][alt["block"]]=row2
    out["paired_block_counts"]=paired_counts(out)
    return out


def known_margin(score):
    cases={}
    for row in score["records"]:
        g=row["group"]
        if g not in KNOWN:
            continue
        case=row["cases"]["default"]
        levels=case["depth_scores"]
        goal_index=min(range(len(levels)),key=lambda i:abs(case["depth_heights_m"][i]-row["height"]))
        rivals=sorted((v for i,v in enumerate(levels) if i!=goal_index),reverse=True)
        minimum=max(max(case["shifted"]),rivals[1])
        cases.setdefault(g,{})[row["id"]]={
            "target_score":case["score"],"spatial_rivals":case["spatial_rivals"],"depth_rivals":case["depth_rivals"],
            "pass_threshold_exclusive_from_existing_curves":minimum,
            "score_deficit_if_rivals_fixed":max(0.0,minimum-case["score"]),
            "global_height_m":case["global_height_m"],"global_score":case["global_score"]
        }
    return cases


def alternate_comparison(score,alt):
    base=score["records"]
    assert all((x["group"],x["id"],x["height"])==(y["group"],y["id"],y["height"])
               for x,y in zip(base,alt["records"]))
    rows={}
    for g in (*KNOWN,"drawing"):
        paired=[(x,y) for x,y in zip(base,alt["records"]) if x["group"]==g]
        a=[x["cases"]["default"] for x,y in paired]
        b=[y["cases"]["default"] for x,y in paired]
        rows[g]={
            "target_score_median_abs_change":median(abs(x["score"]-y["score"]) for x,y in zip(a,b)),
            "target_score_max_abs_change":max(abs(x["score"]-y["score"]) for x,y in zip(a,b)),
            "main_joint_passes":[p["id"] for (p,_),x in zip(paired,a) if x["passed"]],
            "alternative_joint_passes":[q["id"] for (_,q),y in zip(paired,b) if y["passed"]],
            "complete_cases_equal":all(x["cases"]==y["cases"] for x,y in paired),
        }
    return {"groups": rows,"isolated_non_injection_passes":winning_rows(alt)}


def paired_counts(out):
    blocks=out["blocks"]
    counts={}
    for g in KNOWN:
        cases={}
        for name in VARIANTS:
            rows=[x["score_summary"][g][name] for x in blocks]
            passes=[set(x["joint_passes"]) for x in rows]
            cases[name]={
                "n":sum(x["n"] for x in rows),
                "nonzero":sum(x["nonzero"] for x in rows),
                "spatial_passes":sum(x["spatial_passes"] for x in rows),
                "depth_passes":sum(x["depth_passes"] for x in rows),
                "joint_passes":sum(len(x) for x in passes),
                "same_two_first":sorted(passes[0]&passes[1]),
                "same_two_disjoint":sorted(passes[2]&passes[3]),
                "same_all_four":sorted(set.intersection(*passes)),
                "wrong_global_peak_gt_2m_away":sum(x["wrong_global_peak_gt_2m_away"] for x in rows),
            }
        counts[g]=cases
    return counts


if __name__=="__main__":
    print(json.dumps(run(),indent=2,allow_nan=False))
