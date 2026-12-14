"""Measure plotted coordinates in the Khufu article and in the Napoli slides.

Requires PyMuPDF, NumPy and SciPy. All image picks live in embedded raster
coordinates, except where an explicitly declared preview width is used.
No source-array values are reconstructed.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import fitz
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize
from scipy.signal import correlate2d

ARTICLE = "https://doi.org/10.3390/rs14205231"
PDF = "https://mdpi-res.com/d_attachment/remotesensing/remotesensing-14-05231/article_deploy/remotesensing-14-05231.pdf?version=1666593872"
PREPRINT = "https://arxiv.org/pdf/2208.00811v1"
NAPOLI = "https://corradomalangaexperience.com/wp-content/uploads/Napoli_2023_pyramidion.pdf"
DASH = "https://www.dashfoundation.org/downloads/archaeology/as-published/AERAGRAM16_2_GDash.pdf#page=4"
PETRIE = "https://pdfs.petrieproject.com/cu31924012038927.pdf#page=134"
VYSE = "https://archive.org/download/operationscarrie02howa/operationscarrie02howa.pdf#page=164"
PITCHES = (0.56, 0.8, 1.0, 1.6)
JOURNAL_XREFS = {23:(23,206), 24:(24,211), 28:(25,219), 29:(26,224),
                 31:(26,228), 32:(27,233), 33:(27,235), 34:(27,237), 38:(29,251)}
PREPRINT_MATCHES = {24:(18,16,489), 28:(22,18,554), 38:(33,21,565)}

# Each axis entry is [plot bounds, two read ticks, labels at those ticks].
# Coordinates were picked on separately displayed copies, resized to width 1550.
# Refitting straight lines avoids silently treating raster pixels as axis units.
AXES = {
    29: {"x": ([892,1477], [962,1398], [5500,7500]),
         "y": ([53,533], [111,501], [100,700])},
    31: {"x": ([879,1475], [929,1447], [50,550]),
         "y": ([65,573], [129,511], [200,1400])},
    32: {"x": ([881,1478], [930,1442], [50,550]),
         "y": ([38,542], [88,541], [200,2000])},
    33: {"x": ([880,1474], [960,1441], [100,700]),
         "y": ([71,535], [142,497], [200,1200])},
    34: {"x": ([873,1452], [936,1446], [100,900]),
         "y": ([29,538], [95,490], [200,1400])},
    38: {"x": ([895,1478], [949,1450], [50,500]),
         "y": ([46,574], [111,558], [50,400])},
}


def raster(doc, xref):
    p = fitz.Pixmap(doc, xref)
    return np.frombuffer(p.samples, np.uint8).reshape(p.height, p.width, p.n)


def bbox_image(doc, page, xref):
    page_obj = doc[page - 1]
    image = next(item for item in page_obj.get_images(full=True) if item[0] == xref)
    a = raster(doc, xref)
    return {
        "page":page, "xref":xref, "width_height_px":[a.shape[1], a.shape[0]],
        "image_bbox_pt":list(page_obj.get_image_rects(xref)[0]),
        "stream_filter":image[8], "mask_xref":image[1] or None,
        "sha256_decoded_rgb":hashlib.sha256(a.tobytes()).hexdigest(),
        "sha256_stream":hashlib.sha256(doc.xref_stream_raw(xref)).hexdigest(),
    }


def file_hash(path):
    with open(path,"rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def displayed_scale(raster_span, metre_span, raster_error):
    lo, hi = metre_span
    return {
        "span_display_px":raster_span, "delta_span_display_px":raster_error,
        "reference_m":[lo,hi],
        "central_m_per_display_px":round((lo + hi) / 2 / raster_span,6),
        "min_max_m_per_display_px":[round(lo/(raster_span+raster_error),6),
                                   round(hi/(raster_span-raster_error),6)],
    }


def plot_axis(axis, native_scale):
    bounds, ticks, labels = (np.array(x,dtype=float) for x in axis)
    per_small_px = (labels[1] - labels[0])/(ticks[1] - ticks[0])
    per_native_px = per_small_px / native_scale
    span = np.diff(bounds)[0] * per_small_px
    delta = 4
    worst = ((np.diff(bounds)[0] - delta) * np.diff(labels)[0] / (np.diff(ticks)[0] + delta),
             (np.diff(bounds)[0] + delta) * np.diff(labels)[0] / (np.diff(ticks)[0] - delta))
    return {
        "preview_bounds_tick_positions_tick_labels":axis, "preview_width_px":1550,
        "native_plot_extent_px":np.round(bounds*native_scale,2).tolist(),
        "plotted_bounds_in_axis_units":np.round(labels[0]+(bounds-ticks[0])*per_small_px,2).tolist(),
        "plotted_axis_units_per_display_px":round(per_native_px,6),
        "span_axis_units":round(span,3), "min_max_for_2_preview_px_pick_error":np.round(worst,3).tolist(),
    }


def painted_segment_length(a, box):
    x0, y0, x1, y1 = box
    r,g,b = np.moveaxis(a[y0:y1,x0:x1],-1,0)
    y,x = np.nonzero((r>190)&(g>180)&(b<110))
    points = np.stack([x+x0,y+y0],axis=1).astype(float)
    origin = points.mean(axis=0)
    _, _, basis = np.linalg.svd(points-origin,full_matrices=False)
    proj = np.sum((points-origin)*basis[0],axis=1)
    direction = basis[0]*np.sign(basis[0,0])
    return {"roi_xyxy":list(box), "length_px":round(float(np.ptp(proj)),3), "mask_pixels":len(points),
            "angle_deg":round(float(np.degrees(np.arctan2(direction[1],direction[0]))),3),
            "endpoints_xy":np.array(sorted([origin+z*basis[0] for z in (proj.min(),proj.max())],
                                            key=lambda v:v[0])).round(3).tolist()}


def check_background_magnification(first, second):
    # Search fixed exterior texture patches on the same original SAR look.
    # Independent of either yellow locus and every right-hand panel.
    coords = ((280,195),(1040,195),(250,610),(1120,690),(800,160),(980,825))
    picks = []
    half = 19
    radius = 59
    for x,y in coords:
        a = first[y-half:y+half+1,x-half:x+half+1,0].astype(float)
        target = second[y-radius:y+radius+1,x-radius:x+radius+1,0].astype(float)
        a -= a.mean()
        ones = np.ones(a.shape)
        m1 = correlate2d(target,ones,mode="valid")
        m2 = correlate2d(target*target,ones,mode="valid")
        denom = np.sqrt(np.maximum(m2-m1*m1/a.size,1)*np.sum(a*a))
        values = correlate2d(target,a,mode="valid")/denom
        col_y, col_x = np.unravel_index(np.argmax(values),values.shape)
        match = [int(x-radius+half+col_x),int(y-radius+half+col_y)]
        picks.append({"fig31_xy":[x,y],"fig33_xy":match,"r":round(float(np.max(values)),4)})
    xa = np.array([p["fig31_xy"] for p in picks if p["r"]>=.50],dtype=float)
    xb = np.array([p["fig33_xy"] for p in picks if p["r"]>=.50],dtype=float)
    models = [np.polyfit(xa[:,i],xb[:,i],1) for i in (0,1)]
    resid = xb - np.stack([np.polyval(models[i],xa[:,i]) for i in (0,1)],axis=1)
    return {"picks":picks,"mapping_x_then_y_slopes_offsets":np.round(models,6).tolist(),
            "matched_count":len(xa),"residual_rms_xy_px":np.sqrt(np.mean(resid*resid,axis=0)).round(5).tolist()}


def image_colors(im):
    image = im.astype(np.float32)
    return [gaussian_filter(image[:,:,0]-image[:,:,2],3),
            gaussian_filter(image[:,:,1],3)]


def normalize(rows):
    rows = rows - rows.mean(axis=-1,keepdims=True)
    return rows/np.linalg.norm(rows,axis=-1,keepdims=True)


def compare_render(source, target, mode):
    # Restrict the fit to the visible common field. Preserve four disjoint
    # complement tests so an isolated large blob cannot force the scale.
    channels = image_colors(source)
    target_channels = image_colors(target)
    y,x = np.mgrid[40:515:12,126:369:8].reshape(2,-1)
    sampled = np.array([i[y,x] for i in channels])
    select = np.ones(len(x),dtype=bool)
    masks = {"left":x<246,"right":x>=246,"upper":y<280,"lower":y>=280}

    def score(theta, sel=select):
        ax,ay,tx,ty = theta
        X,Y = ax*x+tx,ay*y+ty
        good = (Y>7)&(Y<target.shape[0]-8)&(X>7)&(X<target.shape[1]-8)&sel
        coverage = good.sum()/sel.sum()
        if coverage < .82:
            return .99
        values = np.array([map_coordinates(t,[Y[good],X[good]],order=1,prefilter=False)
                           for t in target_channels])
        r = np.mean(np.sum(normalize(values)*normalize(sampled[:,good]),axis=-1))
        return -r + 0.4*(1-coverage)

    if mode == "slide":
        ranges = [[.8,1.,1.2,1.4,1.6,1.8],[1.07,1.18,1.29,1.40,1.51],
                  [-185,-145,-105,-65,-25,15,55],[-45,-25,-5,15,35]]
        bounds = [(.6,2.),(.98,1.65),(-220,110),(-65,90)]
    else:
        ranges = [[.95,1.,1.05],[.95,1.,1.05],[-10,0,10],[-10,0,10]]
        bounds = [(.9,1.1),(.9,1.1),(-25,25),(-25,25)]

    def fit(start, sel):
        return minimize(lambda h:score(h,sel),start,method="Powell",bounds=bounds,
                        options={"maxiter":75,"ftol":1e-8})

    seeds = sorted((score(h),h) for h in itertools.product(*ranges))[:4]
    optimum = min((fit(h, select) for _,h in seeds),key=lambda f:f.fun)
    checks = {}
    for name, mask in masks.items():
        f = fit(optimum.x,mask)
        checks[name] = {"fit":np.round(f.x,6).tolist(),
                        "complement_score":round(float(-score(f.x,~mask)),6)}
    offset_controls = [float(-score(optimum.x+[0,0,tx,ty]))
                       for tx,ty in ((-40,0),(40,0),(0,-40),(0,40))]
    return {"map":"x_target=a_x*x_source+t_x, y_target=a_y*y_source+t_y",
            "fitted_ax_ay_tx_ty":optimum.x.round(6).tolist(),
            "score":round(float(-optimum.fun),6),
            "source_sampling":"40:515:12 in y and 126:369:8 in x, in the local crop",
            "score_definition":"Mean Pearson correlation of smoothed R-B and G, with a missing-coverage penalty.",
            "checks":checks, "offset_controls":np.round(offset_controls,6).tolist()}


def collect(paper_path, deck_path, preprint_path):
    with fitz.open(paper_path) as paper, fitz.open(deck_path) as deck, fitz.open(preprint_path) as arxiv:
        inventory = {str(k):bbox_image(paper,*v) for k,v in JOURNAL_XREFS.items()}
        lecture_inventory = {str(p):[bbox_image(deck,p,r[0]) for r in deck[p-1].get_images(full=True)]
                             for p in (41,42,43,44)}
        duplicates = []
        for jf,(af,pg,ref) in PREPRINT_MATCHES.items():
            j = inventory[str(jf)]
            e = bbox_image(arxiv,pg,ref)
            duplicates.append({"journal_figure":jf,"arxiv_figure":af,"arxiv_image":e,
                               "decoded_rgb_identical":j["sha256_decoded_rgb"]==e["sha256_decoded_rgb"],
                               "compressed_stream_identical":j["sha256_stream"]==e["sha256_stream"]})

        f23 = {
            "line_50m_XY_endpoints":[[1326,877],[1557,877]],
            "ideal_base_XY_endpoints":[[1316,780],[2389,780]],
            "ideal_apex_XY":[[1852,117]], "ideal_base_y":780,
            "bar":displayed_scale(231,[50,50],3),
            "base":displayed_scale(1073,[230.30,230.43],8),
            "height_check":displayed_scale(663,[146.4,146.8],7),
        }
        f24a = {
            "line_50m_XY_endpoints":[[27.5,982],[301.5,982]],
            "ideal_base_XY_endpoints":[[18,864],[1295,864]],
            "ideal_apex_XY":[[654,56]], "ideal_base_y":864,
            "bar":displayed_scale(274,[50,50],3),
            "base":displayed_scale(1277,[230.30,230.43],10),
            "height_check":displayed_scale(808,[146.4,146.8],9),
        }
        grid_left = [[301,831],[538,1045]]
        grid_right = [[1800.5,2208.5],[511,875]]
        grid_ratio = [float(np.diff(b)[0]/np.diff(a)[0]) for a,b in zip(grid_left,grid_right)]
        f24b_scale = [f24a["bar"]["central_m_per_display_px"]/grid_ratio[0],
                      f24a["height_check"]["central_m_per_display_px"]/grid_ratio[1]]

        king_w = [206.16*.0254,206.43*.0254]
        king_h = [(1921.6-1692.8)*.0254,(1923.7-1692.8)*.0254]
        f28 = raster(paper,219)
        f28b = f28[21:582,930:1372]
        comparison_28 = compare_render(f28b,f28[11:573,247:689],"paper")
        napoli = compare_render(f28b,raster(deck,252),"slide")
        room_28a = {
            "wall_x":[446,554], "ceiling_floor_y":[406,527],
            "width":displayed_scale(108,king_w,4), "height":displayed_scale(121,king_h,4),
            "drawn_floor_to_ridge_y":[527,79],
            "predicted_ridge_m_using_only_King_ceiling_ruler":round(448*(sum(king_h)/2)/121,3),
            "ridge_reference_m":21.1074,
        }
        ruler28 = [room_28a["width"]["central_m_per_display_px"],room_28a["height"]["central_m_per_display_px"]]
        f28b_scale = [ruler28[i]*comparison_28["fitted_ax_ay_tx_ty"][i] for i in (0,1)]
        napoli_scale = [f28b_scale[i]/napoli["fitted_ax_ay_tx_ty"][i] for i in (0,1)]

        right = {str(k):{
            axis:plot_axis(ticks, inventory[str(k)]["width_height_px"][0]/1550)
            for axis,ticks in entry.items()} for k,entry in AXES.items()}
        left_refs = {i:raster(paper,JOURNAL_XREFS[i][1]) for i in (31,33)}
        registration_left = check_background_magnification(left_refs[31],left_refs[33])
        paint_boxes = {31:(580,430,884,520),33:(520,750,1060,870)}
        painted = {str(i):painted_segment_length(left_refs[i],paint_boxes[i]) for i in (31,33)}
        q31,q33 = (painted[str(i)]["length_px"] for i in (31,33))
        s31,s33 = (right[str(i)]["x"]["span_axis_units"] for i in (31,33))
        s31_bounds = right["31"]["x"]["min_max_for_2_preview_px_pick_error"]
        s33_bounds = right["33"]["x"]["min_max_for_2_preview_px_pick_error"]
        parallel = {"yellow_segment_ratio_31_to_33":q31/q33,"right_index_span_ratio_31_to_33":s31/s33,
                    "yellow_ratio_if_each_endpoint_uncertain_by_2_native_px":[(q31-4)/(q33+4),(q31+4)/(q33-4)],
                    "axis_ratio_if_each_tick_and_bound_uncertain_by_2_preview_px":[s31_bounds[0]/s33_bounds[1],s31_bounds[1]/s33_bounds[0]],
                    "same_scale_required_if_ends_correspond":True,
                    "fractional_mismatch_from_common_scale":abs((s31/s33)/(q31/q33)-1),
                    "note":"The left panels share nearly parallel traces on the same SAR background and the same background magnification. The ratio test requires no metre ruler."}
        external = {31:([109.41,123.19],115.77),32:([135.57,151.33],142.97),
                    33:([205.0,230.64],216.82),34:([225.6,269.08],245.2),
                    29:([225.68,257.23],240.27),38:([112.47,134.23],122.43)}
        inferred = {}
        for k,(bounds,center) in external.items():
            axis = right[str(k)]["x"]
            axlo,axhi = axis["min_max_for_2_preview_px_pick_error"]
            inferred[str(k)] = {"external_projected_trace_length_m":center,
                                "external_sensitivity_interval_m":bounds,
                                "m_per_plotted_index_if_extents_match":round(center/axis["span_axis_units"],5),
                                "m_per_plotted_index_sensitivity_interval":np.round([bounds[0]/axhi,bounds[1]/axlo],5).tolist()}
        candidates = {
            str(h):{"hypothetical_samples_over_King_chamber_height":round(sum(king_h)/2/h,3),
                    "rendered_pixels_per_hypothetical_vertical_cell_in_28b":round(h/f28b_scale[1],2),
                    "rendered_pixels_per_hypothetical_vertical_cell_in_Napoli_p41":round(h/napoli_scale[1],2),
                    "figure31_metres_if_its_x_index_directly_had_this_spacing":round(s31*h,2),
                    "figure33_metres_if_its_x_index_directly_had_this_spacing":round(s33*h,2)}
            for h in PITCHES
        }
        return {
            "as_of":"2026-12-13",
            "sources":{"article":ARTICLE,"paper":PDF,"paper_sha256":file_hash(paper_path),
                       "preprint":PREPRINT,"preprint_sha256":file_hash(preprint_path),
                       "napoli":NAPOLI,"napoli_sha256":file_hash(deck_path),
                       "base_survey":DASH,"chamber_survey":PETRIE,"ridge_survey":VYSE},
            "paper_embedded_image_inventory":inventory,"preprint_checks":duplicates,
            "napoli_embedded_image_inventory":lecture_inventory,
            "pyramid_plan_ruler_checks":{"fig23b":f23,"fig24a":f24a,
                "reference_base_m":230.363,"reference_ideal_height_m":146.6,
                "note":"Read the dashed original pyramid outline. The clipped actual pyramid apex is unsuitable. Base and height confirm the scale of the drawn cross-section. They do not give a sampled radar scale or independently localize the heatmap.",
                "fig24b_grid_line_transfer":{"fig24a_x_pair_and_y_pair_px":grid_left,
                    "fig24b_x_pair_and_y_pair_px":grid_right,
                    "b_px_per_a_px_x_y":np.round(grid_ratio,6).tolist(),
                    "approx_m_per_display_px_x_y":np.round(f24b_scale,6).tolist(),
                    "min_max_if_each_grid_line_uncertain_by_3_px":[
                        np.round([f24a[k]["min_max_m_per_display_px"][0]*(np.diff(a)[0]-6)/(np.diff(b)[0]+6),
                                  f24a[k]["min_max_m_per_display_px"][1]*(np.diff(a)[0]+6)/(np.diff(b)[0]-6)],6).tolist()
                        for a,b,k in zip(grid_left,grid_right,("bar","height_check"))],
                    "qualification":"Approximate affine transfer of thin display guide lines only. Registration of the heat field over the entire plate would be an additional assumption."}},
            "zed_checks":{
                "fig28a_King_chamber_ruler":room_28a,
                "paper_fig28b_crop_xyxy_exclusive":[930,21,1372,582],
                "to_fig28a_crop_xyxy_exclusive":[247,11,689,573],
                "fig28b_to_28a":comparison_28,"fig28b_to_Napoli_p41_xref_252":napoli,
                "approx_m_per_display_px_28b_x_y":np.round(f28b_scale,6).tolist(),
                "approx_m_per_display_px_Napoli_p41_x_y":np.round(napoli_scale,6).tolist(),
                "error_scope":"Indoor rulers combine field geometry and architectural drawing picks. The colour transfer confirms reused rendered content. Error envelopes do not include unknown author-side overlays or shear.",
                "napoli_p43_final_simulation":{
                    "page_title":"Simulazione finale","xref":268,
                    "plot_field_xyxy_approx":[44,35,667,765],
                    "x_ticks_native_px_and_labels":[[102,648],[20,200]],
                    "y_ticks_native_px_and_labels":[[102,741],[20,200]],
                    "native_display_px_per_axis_unit_x_y":[round(546/180,5),round(639/180,5)],
                    "interpretation":"This p43 raster shows the acoustic simulation. It is a different figure from the p41 SAR and its numerical axes are unitless on the shown slide."
                }},
            "printed_tomography_axes":{"names":["Azimuth-depth (pixel)","Range-depth (pixel)"],
                "figures":right,"left_independent_yellow_paint_measurement":painted,
                "left_independent_background_magnification":registration_left,
                "length_ratio_test":parallel,
                "external_optical_registration_comparator":{"values":inferred,
                    "input_sha256":"5eff264e2538435b885b9210a2adfba370844cfccb2d546ae6c6e9ead303f9c4",
                    "source":"Public journal plates, Esri optical reference and Dash survey. Optical lengths are external comparator values, not re-fit in this script.",
                    "source_url":"https://www.arcgis.com/home/item.html?id=b3d3eae1f3b343729d5e4b8729d81fcc",
                    "condition":"M/index estimates assume endpoints of the painted line map to the two plot limits. The inconsistent ratio shows that interpretation cannot be used across figures. It need not be how the authors assigned the plot labels."}},
            "candidate_spacings_m":candidates,
            "candidate_provenance":{
                "asi_L1A_spotlight_2C_url":"https://www.asi.it/wp-content/uploads/2021/03/CSG-Mission-and-Products-Description-defpdf.pdf#page=39",
                "0.56_m":"ASI listed L1A azimuth line spacing for Spotlight-2C. Scene mode remains unverified.",
                "0.8_m":"ASI listed Spotlight-2C azimuth and ground-range nominal widths. Malanga also says about 0.8 m on a full pass.",
                "1.0_m":"Authors' stated spatial resolution per pixel in journal section 5.2.",
                "1.6_m":"Malanga's example after halving the synthetic aperture. Separately calls it the pixel width when discussing the Zed.",
                "malanga_video":"https://www.youtube.com/watch?v=21I0oAjEIdk&t=4040s",
                "split_aperture_video":"https://www.youtube.com/watch?v=dNRtWjYQLLA&t=3702s"
            },
            "conclusion":[
                "The PDF files expose 8-bit coloured exports, PDF placement and intermediate plotting coordinates. The same Zed field recurs at a different size with anisotropic scaling.",
                "0.56, 0.8, 1.0 and 1.6 m can all be resampled to the display scales. They do not equal the measured display-pixel scales. Equating the painted endpoints to the right-plot limits fails for a common metres-per-index scale in Figures 31 and 33.",
                "Native spacing, grid origin and the point-spread width remain unidentified. A physical source array with coordinate vectors or a traceable native-to-plot transform is needed to distinguish the candidates."
            ],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, required=True)
    parser.add_argument("--preprint", type=Path, required=True)
    parser.add_argument("--napoli", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = collect(args.paper, args.napoli, args.preprint)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
