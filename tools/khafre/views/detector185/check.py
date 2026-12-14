"""Small direction-by-direction check of the Khafre Phase I absorber.

Supply the directory containing the two PDG range tables. Results use an
ideal centered stack and independent continuous-loss transport.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


FOOT = 0.3048
IRON_DENSITY = 7.874
ROCK_DENSITY = 2.2
MUON_MASS = 0.10565839
IRON_VERTICAL_FT = 4.0
PLANES_FT = ((-4.5, 4.5, 3), (-0.5, 3, 3), (0.5, 3, 3))
SOURCES = {
    "apparatus": "https://www.osti.gov/servlets/purl/4426923#page=4",
    "thickness": "https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=3",
    "predesign": "https://alvarezphysicsmemos.lbl.gov/physics_pdfs/APM621-630.pdf#page=8",
    "flux": "https://arxiv.org/pdf/1509.06176#page=2",
    "range": "https://pdg.lbl.gov/2024/AtomicNuclearProperties/MUE/",
}
DIRECTIONS = (
    (0, 0), (25, 90), (35, 0), (35, 45), (35, 90), (45, 90), (50, 45),
    (13.56248, 161.08025), (36.07599, 161.08025),
    (25.44551, 207.72901), (46.61956, 207.72901),
)


def read_range(path):
    columns = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) < 9:
            continue
        try:
            energy, length = float(fields[0]) / 1000, float(fields[8])
        except ValueError:
            continue
        if energy > 0.01:
            columns.append((energy, length))
    table = np.log(np.array(columns).T)
    assert (np.diff(table, axis=1) > 0).all()
    return table


def interpolate(x, xp, yp):
    q = np.log(x)
    assert np.min(q) >= xp[0] and np.max(q) <= xp[-1]
    return np.exp(np.interp(q, xp, yp))


def influx(energy, u, rule):
    cos_eff = np.sqrt((u**2 + 0.102573**2 - 0.068287 * u**0.958633
                       + 0.0407253 * u**0.817285) /
                      (1 + 0.102573**2 - 0.068287 + 0.0407253))
    nodes, weights = rule
    log_width = np.log(2000 / energy)
    p = energy[..., None] * np.exp((nodes + 1) / 2 * log_width[..., None])
    d = 1.1 * p * cos_eff
    differential = 0.14 * (p + 3.64 / cos_eff**1.29)**-2.7
    differential *= 1 / (1 + d / 115) + 0.054 / (1 + d / 850)
    return np.sum(weights * p * differential, axis=-1) * log_width / 2


def interval(slope, column):
    lo = max(-plane[column] - plane[0] * slope for plane in PLANES_FT)
    hi = min(plane[column] - plane[0] * slope for plane in PLANES_FT)
    return lo, hi


def iron_chord_ft(x, slope):
    bottom, top = (-4.5, -0.5)
    if abs(slope) < 1e-15:
        return np.where(abs(x) <= 3, IRON_VERTICAL_FT, 0.0)
    ends = np.sort(np.stack(((-3 - x) / slope, (3 - x) / slope)), axis=0)
    return np.maximum(0, np.minimum(top, ends[1]) - np.maximum(bottom, ends[0]))


def comparison(zenith, azimuth, rock, iron, order):
    rule = np.polynomial.legendre.leggauss(order)
    nodes, weights = rule
    z, a = np.deg2rad([zenith, azimuth])
    u = np.cos(z)
    east, north = np.tan(z) * np.array([np.sin(a), np.cos(a)])
    x0, x1 = interval(east, 1)
    y0, y1 = interval(north, 2)
    assert x1 > x0 and y1 > y0
    # North-south endpoints are in the iron outline for all ideal triggers.
    cuts = [x0, x1]
    for zplane in (-4.5, -0.5):
        for edge in (-3, 3):
            cuts.append(float(np.clip(edge - zplane * east, x0, x1)))
    cuts = np.unique(cuts)
    dx = np.diff(cuts)
    x = cuts[:-1, None] + dx[:, None] * (nodes + 1) / 2
    weight = dx[:, None] * weights / (2 * (x1 - x0))
    assert np.isclose(weight.sum(), 1)
    lengths = iron_chord_ft(x, east)
    assert (lengths > 0).all() and (lengths <= 4 + 1e-12).all()

    # Use the same ideal straight-ray rock chord for every footprint point.
    half_base, top = 215.3 / 2, 136.4
    batter = 1 / np.tan(np.deg2rad(53 + 10 / 60))
    faces = [(half_base - sign * off) / (batter + sign * slope)
             for off, slope in [(15.5, east), (4, north)]
             for sign in (-1, 1) if batter + sign * slope > 0]
    rise = min(top, *faces)

    def solid_flux(thick_ft, removed_rock_m):
        iron_gcm2 = 100 * IRON_DENSITY * thick_ft * FOOT / u
        first_iron_range = np.exp(iron[1, 0])
        exit_energy = interpolate(np.maximum(iron_gcm2, first_iron_range), *iron[::-1])
        exit_rock_range = interpolate(exit_energy, *rock)
        # Continue the tiny (<12 MeV) equivalent residual column to the zero-iron boundary.
        exit_rock_range *= np.minimum(iron_gcm2 / first_iron_range, 1)
        total_range = (rise - removed_rock_m) / u * 100 * ROCK_DENSITY + exit_rock_range
        surface_energy = MUON_MASS + interpolate(total_range, *rock[::-1])
        return influx(surface_energy, u, rule), surface_energy

    finite, finite_energy = solid_flux(lengths, 0)
    full, full_energy = solid_flux(4, 0)
    finite_air, _ = solid_flux(lengths, 5)
    full_air, _ = solid_flux(4, 5)
    full_signal = full_air / full - 1
    finite_signal = np.sum(weight * finite_air) / np.sum(weight * finite) - 1
    return dict(zenith_deg=zenith, azimuth_clockwise_from_north_deg=azimuth,
                projected_aperture_m2=(x1 - x0) * (y1 - y0) * FOOT**2 * u,
                partial_area_fraction=np.sum(weight * (lengths < 4 - 1e-12)),
                mean_iron_fraction=np.sum(weight * lengths) / 4,
                min_iron_fraction=iron_chord_ft(np.array([x0, x1]), east).min() / 4,
                rock_rise_m=rise, solid_full_threshold_GeV=full_energy,
                solid_min_finite_threshold_GeV=finite_energy.min(),
                solid_flux_change_pct=100 * (np.sum(weight * finite) / full - 1),
                full_5m_air_excess_pct=100 * full_signal,
                finite_5m_air_excess_pct=100 * finite_signal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path, help="directory containing the PDG text tables")
    args = parser.parse_args()
    inputs = [args.tables / f"muE_{name}.txt" for name in ("calcium_carbonate", "iron_Fe")]
    rock, iron = [read_range(path) for path in inputs]
    small = [comparison(*direction, rock, iron, 16) for direction in DIRECTIONS]
    rows = [comparison(*direction, rock, iron, 32) for direction in DIRECTIONS]
    for low, high in zip(small, rows):
        np.testing.assert_allclose(list(low.values()), list(high.values()), rtol=0, atol=0.01)
    east_edge = rows[4]
    np.testing.assert_allclose(east_edge["partial_area_fraction"],
                               1.5 / (7.5 - 5 * np.tan(np.deg2rad(35))), rtol=0, atol=1e-12)
    assert rows[0]["partial_area_fraction"] == rows[2]["partial_area_fraction"] == 0
    masses = {str(w): w * 6 * 4 * FOOT**3 * IRON_DENSITY for w in (6, 9)}
    print(json.dumps(dict(
        sources=SOURCES,
        inputs_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        dense_prism_metric_tonnes=masses,
        dense_prism_short_tons={k: v / 0.90718474 for k, v in masses.items()},
        rows=rows,
    ), indent=2))


if __name__ == "__main__":
    main()
