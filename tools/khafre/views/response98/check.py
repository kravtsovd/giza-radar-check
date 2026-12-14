#!/usr/bin/env python3
"""Audit the rounded Alvarez residual panels with only the printed counts.

Run with the Fig. 8-11 transcription as the sole positional input. The grid
columns must be row, col, observed, predicted, printed_deviation, and
chamber_illustration. No target geometry or fitted target signal is used.

Primary source: https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=6
"""

import argparse
import csv
from dataclasses import dataclass
from itertools import groupby
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class Cell:
    row: int
    col: int
    observed: int
    predicted: int
    figure10: int | None
    figure11: int | None

    @property
    def north(self):
        return math.cos(math.radians(46.5 + 3 * self.row))

    @property
    def in_cone(self):
        up = math.sin(math.radians(46.5 + 3 * self.row))
        up *= math.sin(math.radians(46.5 + 3 * self.col))
        return up >= math.cos(math.radians(35))

    def in_patch(self, margin=0):
        return 14 - margin <= self.row <= 16 + margin and 5 - margin <= self.col <= 9 + margin


def read(path):
    def integer(value):
        return None if value in ("", "dot1") else int(value)

    with path.open(newline="") as source:
        records = [
            Cell(
                int(row["row"]), int(row["col"]), int(row["observed"]),
                int(row["predicted"]), integer(row["printed_deviation"]),
                integer(row["chamber_illustration"]),
            )
            for row in csv.DictReader(source)
        ]
    assert len(records) == len({(v.row, v.col) for v in records}) == 900
    return records


def inferred_expectation(observed, residual):
    """Invert (observed - expectation) / sqrt(expectation)."""
    root = math.sqrt(residual * residual + 4 * observed)
    value = ((root - residual) / 2) ** 2
    assert math.isclose((observed - value) / math.sqrt(value), residual, abs_tol=1e-10)
    return value


def scale_interval(cell, panel, baseline_rounding):
    q = getattr(cell, panel)
    return (
        inferred_expectation(cell.observed, q + 0.5) / (cell.predicted + baseline_rounding),
        inferred_expectation(cell.observed, q - 0.5) / (cell.predicted - baseline_rounding),
    )


def scale_fit(records, panel, baseline_rounding):
    intervals = [
        scale_interval(cell, panel, baseline_rounding)
        for cell in records if getattr(cell, panel) is not None
    ]
    endpoints = sorted(
        (endpoint, delta)
        for low, high in intervals
        for endpoint, delta in ((low, 1), (high, -1))
    )
    changes = [
        (location, sum(signed for _, signed in events))
        for location, events in groupby(endpoints, key=lambda event: event[0])
    ]
    score = 0
    best = 0
    best_intervals = []
    for (location, change), (next_location, _) in zip(changes, changes[1:]):
        score += change
        if score > best:
            best, best_intervals = score, []
        if score == best:
            best_intervals.append([location, next_location])
    return {
        "bins": len(intervals),
        "compatible_at_scale_one": sum(low <= 1 <= high for low, high in intervals),
        "max_compatible": best,
        "max_compatible_intervals": best_intervals,
    }


def pearson(records, values, match_total):
    multiplier = 1.0
    if match_total:
        multiplier = sum(cell.observed for cell in records) / sum(values)
    return sum(
        (cell.observed - expected * multiplier) ** 2 / (expected * multiplier)
        for cell, expected in zip(records, values)
    )


def north_undo(records):
    def one(factor):
        expected = [cell.predicted / (1 + factor * cell.north) for cell in records]
        return {
            "coefficient": factor,
            "chi2": pearson(records, expected, False),
            "chi2_matching_observed_total": pearson(records, expected, True),
        }

    return [one(coefficient) for coefficient in (-0.15, -0.06, 0, 0.06, 0.15)]


def tally(records):
    observed = sum(cell.observed for cell in records)
    predicted = sum(cell.predicted for cell in records)
    return {"bins": len(records), "observed": observed, "prediction": predicted,
            "observed_over_prediction": observed / predicted}


def remove_scale_and_north(cells, values):
    weights = [cell.predicted for cell in cells]
    mean_n = sum(w * c.north for w, c in zip(weights, cells)) / sum(weights)
    norm = sum(w * (c.north - mean_n) ** 2 for w, c in zip(weights, cells))
    constant = sum(y * math.sqrt(w) for y, w in zip(values, weights)) / sum(weights)
    slope = sum(y * math.sqrt(w) * (c.north - mean_n)
                for y, w, c in zip(values, weights, cells)) / norm
    return [y - math.sqrt(w) * (constant + slope * (c.north - mean_n))
            for y, w, c in zip(values, weights, cells)]


def control(records, cone, scale):
    patch = [cell for cell in records if cell.in_patch()]
    assert len(patch) == 15 and all(c.in_cone and c.figure11 is not None for c in patch)
    raw_delta = [cell.figure11 - cell.figure10 for cell in patch]
    figures = [inferred_expectation(c.observed, c.figure11) for c in patch]
    lower = [inferred_expectation(c.observed, c.figure11 + 0.5) for c in patch]
    upper = [inferred_expectation(c.observed, c.figure11 - 0.5) for c in patch]
    total = sum(c.predicted for c in patch)

    def norm(values):
        flat = [values.pop(0) if c.in_patch() else 0.0 for c in cone]
        return math.hypot(*remove_scale_and_north(cone, flat))

    fixed_units = [(c.predicted - e / scale) / math.sqrt(c.predicted)
                   for c, e in zip(patch, figures)]
    strongest = sorted(
        ((c.row, c.col, 1 - e / (scale * c.predicted)) for c, e in zip(patch, figures)),
        key=lambda x: x[-1], reverse=True,
    )[:3]
    return {
        **tally(patch),
        "figure11_minus_figure10": raw_delta,
        "core_dense_deficit": total - sum(figures),
        "core_dense_deficit_rounding_interval": [total - sum(upper), total - sum(lower)],
        "core_dense_deficit_scale_corrected": total - sum(figures) / scale,
        "core_dense_deficit_scale_corrected_rounding_interval":
            [total - sum(upper) / scale, total - sum(lower) / scale],
        "core_dense_deficit_if_fixed_figure9_denominator":
            sum(c.predicted - c.observed + c.figure11 * math.sqrt(c.predicted) for c in patch),
        "max_three_dense_deficit_fractions_after_scale_correction": strongest,
        "inferred_off_patch_scale_used": scale,
        "core_projected_norm_as_used_in_zed_counts": norm(raw_delta.copy()),
        "core_projected_norm_in_fixed_figure9_units_after_scale_correction": norm(fixed_units),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directions", type=Path)
    args = parser.parse_args()
    records = read(args.directions)
    fit = [cell for cell in records if cell.predicted > 30]
    cone = [cell for cell in records if cell.in_cone]
    assert len(fit) == 750 and len(cone) == 432
    sidebands = {}
    for margin in (2, 3):
        sideband = [cell for cell in fit if not cell.in_patch(margin)]
        sidebands[str(margin)] = {
            panel: {
                str(tolerance): scale_fit(sideband, panel, tolerance)
                for tolerance in (0.0, 0.5)
            }
            for panel in ("figure10", "figure11")
        }
    low, high = sidebands["2"]["figure11"]["0.0"]["max_compatible_intervals"][0]
    scale = (low + high) / 2
    pairs = [cell for cell in records
             if not cell.in_patch() and cell.figure10 is not None and cell.figure11 is not None]
    differences = sorted({c.figure11 - c.figure10 for c in pairs})
    result = {
        "source": "https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=6",
        "all_figures_8_9": tally(records),
        "historical_pearson_selection": tally(fit),
        "cone_bin_centers": tally(cone),
        "off_patch_panel_integer_differences":
            {d: sum(c.figure11 - c.figure10 == d for c in pairs) for d in differences},
        "off_patch_scale_fit": sidebands,
        "north_inverse_test": north_undo(fit),
        "control": control(records, cone, scale),
        "implied_total_deficit_if_equal_total_renormalized":
            sum(c.predicted for c in records) * (1 - 1 / scale),
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
