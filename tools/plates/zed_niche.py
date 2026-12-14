"""Convert original surveys and desk digitizations to a common metric table."""

import argparse
from math import log2,sqrt
from itertools import accumulate
from json import dumps, loads
from math import hypot
from pathlib import Path
from statistics import mean

# a front-wall width and a complete niche section use different stone faces.
HERE = Path(__file__).resolve().parent
INCH = 0.0254


def metric(metres):
    return round(metres, 6)


def from_in(inches):
    return metric(inches * INCH)


def closed_span(readings):
    values = list(readings)
    return [min(values), max(values)]


def wall_offset(points, dimension):
    low, high = points
    return dimension / (high - low)


def graphic_reading(drawing):
    z_px = drawing["floor_then_upper_edges_y_px"]
    z_factor = wall_offset([z_px[-1], z_px[0]], drawing["niche_cap_z_m_from_wall_eave_anchor"])
    z_m = [(z_px[0] - z) * z_factor for z in z_px]
    result = {
        "sampled_upper_edges_m": [round(z, 3) for z in z_m[1:]],
        "sampled_rises_m": [round(b - a, 3) for a, b in zip(z_m, z_m[1:])],
        "working_graphical_error_m": drawing["working_graphical_error_m"],
    }
    if "tier_clear_width_x_px" in drawing:
        x_factor = wall_offset(drawing["eave_width_x_px"], drawing["wall_width_m"])
        result["sampled_width_m"] = [
            round((right - left) * x_factor, 3)
            for left, right in drawing["tier_clear_width_x_px"]
        ]
    return result


def calculate(raw):
    p = raw["petrie"]
    sm = raw["smyth"]
    cumulative = list(accumulate(p["tier_height_mean_in"]))
    steps = []
    for i, (width, rise, z) in enumerate(zip(p["tier_width_mean_in"], p["tier_height_mean_in"], cumulative)):
        front_mid_back = p["tier_width_deviation_at_three_elevations_in"][i]
        box_heights = [rise + offset for offset in p["tier_height_spot_deviations_in"][i] if offset is not None]
        span_widths = [width + deviation for row in front_mid_back for deviation in row]
        span_front = [width + row[0] for row in front_mid_back]
        steps.append({
            "bottom_up_level": i + 1,
            "petrie_width_mean_m": from_in(width),
            "petrie_width_observed_span_m": [from_in(v) for v in closed_span(span_widths)],
            "petrie_front_width_three_elevation_positions_m": [from_in(v) for v in span_front],
            "petrie_height_of_level_m": from_in(rise),
            "petrie_height_observed_span_m": [from_in(v) for v in closed_span(box_heights)],
            "petrie_z_range_m": [from_in(z - rise), from_in(z)],
            "smyth_width_m": from_in(sm["tier_width_in"][i]),
            "smyth_width_is_estimate": sm["upper_widths_estimated"][i],
            "smyth_height_mean_m": from_in(sm["tier_mean_reported_height_in"][i]),
            "smyth_height_two_readings_m": [from_in(v) for v in sm["tier_height_readings_in"][i]],
            "maragioglio_rinaldi_width_label_m": raw["maragioglio_rinaldi"]["tier_width_m"][i],
        })

    k_center = mean(p["king_wall_north_and_south_both_to_s_of_pyramid_center_in"])
    q_e_apex = p["queen_east_roof_apex_to_n_of_pyramid_center_in"]
    q_e_center_n_rel_ridge = (
        p["queen_east_mean_wall_offset_n_from_apex_in"] - p["queen_east_mean_wall_offset_s_from_apex_in"]
    ) / 2
    niche_center_s = p["niche_midpoints_to_s_of_plumb_below_roof_in"][0] - q_e_apex
    dz = from_in(p["king_floor_above_pavement_in"] - p["queen_floor_at_north_side_of_niche_above_pavement_in"])
    signed_offset = from_in(k_center + q_e_apex)
    author = raw["author_figures"]
    asserted_offset = author["chamber_offset_m"]

    return {
        "tiers": steps,
        "total_height_m": {
            "petrie": from_in(cumulative[-1]),
            "smyth_printed": from_in(sm["niche_total_reported_height_in"]),
            "smyth_sum_of_rounded_rows": from_in(sum(sm["tier_mean_reported_height_in"])),
            "perring": from_in(raw["perring"]["recess_height_in"]),
        },
        "petrie_mean_width_step_decreases_m": [
            from_in(a - b) for a, b in zip(p["tier_width_mean_in"], p["tier_width_mean_in"][1:])
        ],
        "petrie_mean_width_cross_site_check_with_author_claim": {
            "author_base_width_m": author["asserted_niche_base_width_m"],
            "petrie_base_mean_m": steps[0]["petrie_width_mean_m"],
            "author_above_petrie_mean_mm": round(1000 * (author["asserted_niche_base_width_m"] - steps[0]["petrie_width_mean_m"]), 3),
            "author_above_petrie_largest_reading_mm": round(1000 * (author["asserted_niche_base_width_m"] - steps[0]["petrie_width_observed_span_m"][1]), 3),
        },
        "petrie_regular_niche_depth_observed_span_m": [
            from_in(v) for v in closed_span(value for tier in p["niche_original_depth_between_faces_in"] for value in tier)
        ],
        "petrie_open_adjoining_tunnel": {
            "mr_irregular_end_m_from_east_chamber_wall": raw["maragioglio_rinaldi"]["forced_tunnel_end_m_from_east_chamber_wall"],
            "mr_entrance_above_floor_m": raw["maragioglio_rinaldi"]["forced_tunnel_typical_invert_above_niche_floor_m"],
            "mr_bore_height_m": raw["maragioglio_rinaldi"]["forced_tunnel_typical_clear_height_m"],
        },
        "metric_graphical_cross_checks": {
            name: graphic_reading(drawing) for name, drawing in raw["digitized_drawings"].items()
        },
        "offsets": {
            "displayed_wavelength_calculation_1409p8_divided_by_128_m": metric(author["claimed_water_speed_m_s"] / author["quoted_frequency_hz"]),
            "king_chamber_center_s_from_pyramid_center_m": from_in(k_center),
            "queen_east_roof_plumb_n_from_pyramid_center_m": from_in(q_e_apex),
            "king_center_to_queen_east_roof_plumb_NS_m": signed_offset,
            "king_center_to_queen_east_wall_midline_NS_m": from_in(k_center + q_e_apex + q_e_center_n_rel_ridge),
            "petrie_king_center_to_queen_roof_axis_minus_author_mm": round((signed_offset - asserted_offset) * 1000, 2),
            "king_center_to_lowest_niche_tier_center_NS_m": from_in(k_center - niche_center_s),
            "king_floor_minus_niche_sill_z_m": dz,
            "king_center_to_queen_roof_plumb_diagonal_in_NS_projection_with_floor_difference_m": round(hypot(signed_offset, dz), 4),
            "pyramid_NS_midplane_to_top_great_step_N_face_S_m": from_in(p["gallery_step_north_face_midsurvey_to_s_of_pyramid_center_in"]),
            "pyramid_NS_midplane_to_north_end_of_gallery_m": from_in(p["gallery_lower_end_to_n_of_pyramid_center_in"]),
            "queen_east_roof_axis_to_subterranean_chamber_center_NS_m": from_in(
                p["subterranean_center_s_of_pyramid_center_in"] + q_e_apex
            ),
            "author_one_open_end_implied_model_length_m": metric(author["quoted_model_air_speed_m_s"] / (4 * author["quoted_model_frequency_hz"])),
            "author_model_length_minus_drawn_cylinder_h_m": metric(
                author["one_open_end_first_row_model_length_m"] - author["pictured_reconstruction_height_m"]
            ),
        },
    }


# the bottom tier fixes the scale. The other four are never fitted.
def errors(pred, values):
    delta = [p-v for p, v in zip(pred, values, strict=True)]
    rel = [100 * d / v for d,v in zip(delta, values, strict=True)]
    return dict(predicted=pred, signed_error=delta, percent_error=rel,
                mean_absolute_error=mean(map(abs,delta)),
                worst_error=max(map(abs,delta)),
                upper_four_mean_absolute_percent=mean(map(abs,rel[1:])),
                upper_four_rms_percent=sqrt(mean(x*x for x in rel[1:])))


def follow(name, widths, a, b):
    result = dict(width_m=widths)
    for key, vals in [('A',a), ('B',b)]:
        result[key] = {}
        for sign, series in [('as_printed',vals), ('reversed',vals[::-1])]:
            result[key][sign] = {
                rule: errors([series[0]*(w/widths[0])**p for w in widths],series)
                for rule,p in [('f_times_width_fixed',-1),('f_over_width_fixed',1)]
            }
    return name,result


def step_test(series):
    # Adjacent intervals must intersect for any true geometric progression.
    # The test is necessary, not generally sufficient.
    def interval(r):
        low=max((y-r)/(x+r) for x,y in zip(series,series[1:]))
        high=min((y+r)/(x-r) for x,y in zip(series,series[1:]))
        return dict(largest_lower=low,smallest_upper=high,
                    all_adjacent_intervals_intersect=low<=high)
    steps=[b/a for a,b in zip(series,series[1:])]
    return dict(step_ratios=steps, cents=[-1200*log2(x) for x in steps],
                inferred_twice_the_step=[2*x for x in steps],
                last_digit_half=interval(.005),full_last_digit=interval(.01))


def formula(d):
    a,b = d['printed_A'],d['printed_B']
    f, gain, base = 32.9, 3.89, 1.587
    desc=d['described_bottom_first']
    tests={}
    for label,ns in [('integer_positions',list(range(5))),
                     ('integer_reversed',list(range(4,-1,-1))),
                     ('stated_numbers',desc),('stated_reversed',desc[::-1])]:
        raw=[f * gain * base**n / (2**(n-1)) for n in ns]
        tests[label] = dict(n=ns,
                            A=errors(raw,a), B=errors([r/gain for r in raw],b))
    return dict(exponents=tests, adjacent_A=step_test(a),adjacent_B=step_test(b),
                implied_gains=[x/y for x,y in zip(a,b)],
                numerical_step=base/2, descending_cents=-1200*log2(base/2),
                step_four_semitones=2**(-1/3),
                ratio_three_steps=(base/2)**3, exact_base_for_octave=2**(2/3),
                labels_from_bottom=['Do','Sol#','Mi','Do','Sol#'],
                implied_B0_at_n0=2*f, first_B_depends_on_gain_or_width=False,
                cubits_m_if_nominal_0p5234=[x*.5234 for x in desc],
                unit_note='The argument of a power must be normalized to be dimensionless here. The numerical value of a width changes when the length unit changes.')


def compare(report,arch):
    data=report['arithmetic']
    author=report['readings']['author_figures']
    tiers=arch['tiers']
    a,b=data['printed_A'],data['printed_B']
    rows=[('Petrie_means',[t['petrie_width_mean_m'] for t in tiers]),
          ('Petrie_front_rows_mean',[mean(t['petrie_front_width_three_elevation_positions_m']) for t in tiers]),
          ('Smyth_three_upper_estimates',[t['smyth_width_m'] for t in tiers]),
          ('Maragioglio_Rinaldi',[t['maragioglio_rinaldi_width_label_m'] for t in tiers])]
    c=author['quoted_model_air_speed_m_s']
    tube=author['one_open_end_first_row_model_length_m']
    image=author['pictured_reconstruction_height_m']
    def lengths(vals,speed):
        return dict(half=[speed/(2*v) for v in vals],quarter=[speed/(4*v) for v in vals])
    spans=[t['petrie_width_observed_span_m'] for t in tiers]
    def compatible(vals):
        intervals=[[lo*vals[0]/v,hi*vals[0]/v] for (lo,hi),v in zip(spans,vals)]
        return dict(implied_bottom_width_intervals_m=intervals,
                    any_common_base=max(x[0] for x in intervals)<=min(x[1] for x in intervals))
    def candidate(s):
        return dict(A_m=lengths(a,s),B_m=lengths(b,s),
                    metres_at_65p8=s/(4*b[0]),
                    three_times_this_length_m=3*s/(4*b[0]),
                    drawn_cylinder_quarter_mode_Hz=s/(4*image),
                    assumed_tube_quarter_mode_Hz=s/(4*tube))
    def reverse_half(widths,speed):
        reversed_A=a[::-1]
        predicted=[speed/(2*f) for f in reversed_A]
        return dict(predicted_m=predicted,observed_m=widths,
                    in_observed_span=[lo<=pred<=hi for pred,(lo,hi) in zip(predicted,spans)],
                    implied_speeds_m_s=[2*w*f for w,f in zip(widths,reversed_A)])
    L=[c/(4*hz) for hz in b]
    times=[v*x for v,x in zip(L,data['described_bottom_first'])]
    tube_table=dict(lengths_m=L,times_n_m=times,
                    implied_air_speeds_m_s=[4*l*f for l,f in zip(data['lengths_printed_m'],b)],
                    L_minus_printed_m=[u-v for u,v in zip(L,data['lengths_printed_m'])],
                    product_minus_printed_m=[u-v for u,v in zip(times,data['n_times_lengths_printed'])],
                    exponent_map_if_cubit_labels=[2*(3-x) for x in data['described_bottom_first']])
    def base_change(value):
        freq=[2*32.9*3.89*(value/2)**index for index in range(5)]
        return dict(A=freq,cents_per_step=-1200*log2(value/2),ratio_three_steps=(value/2)**3,
                    cents_over_three_steps=-3600*log2(value/2),differences_from_printed=errors(freq,a))
    alternatives={str(x):base_change(x) for x in [
        author['asserted_niche_base_width_m'], 1.5698, rows[0][1][0], *spans[0], 2**(2/3), 3*.523,3*20.59*INCH]}
    return dict(formula=formula(data),tube_table=tube_table,one_number_width_sensitivity=alternatives, physical_interpretations={
        'reverse_A_halfwave_at_342':reverse_half(rows[0][1],342),
        'reverse_A_halfwave_at_343':reverse_half(rows[0][1],343),
        'tube_lengths':{str(s):candidate(s) for s in [c,343]},
        'naive_half_wave_modes_on_measured_widths_Hz':[c/(2*w) for w in rows[0][1]],
        'naive_quarter_wave_modes_on_measured_widths_Hz':[c/(4*w) for w in rows[0][1]],
        'petrie_proportional_A_interval_check':compatible(a),
        'petrie_proportional_B_interval_check':compatible(b),
        'petrie_nominal_widths_error_m':errors([x*.5234 for x in data['described_bottom_first']],rows[0][1]),
        'bottom_fit':dict(follow(k,v,a,b) for k,v in rows)},
        limits='The stepped niche is open along the front. The tube rules are scale tests. They omit coupling, end corrections and boundary impedance. An interval is a range across observed surfaces, not a confidence bound.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    d=loads((HERE / 'zed_niche_inputs.json').read_text(encoding='utf8'))
    arch=calculate(d['readings'])
    assert arch["total_height_m"]["petrie"] == 4.66852
    assert arch["offsets"]["author_one_open_end_implied_model_length_m"] == 1.299392
    assert len(arch["tiers"])==5
    ret=dict(survey=arch,tests=compare(d,arch))
    txt=dumps(ret,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if args.out:
        args.out.write_text(txt,encoding='utf8')
    else:
        print(txt,end='')


if __name__=='__main__':
    main()

