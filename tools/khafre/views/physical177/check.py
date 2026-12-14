"""Exploratory shared cavity diagnostic. All coordinates use the drawing's local frame."""
import argparse
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np
from scipy.ndimage import label
from scipy.sparse import coo_matrix

GRID = (5, 5, 20)
FRACTION = 0.70
COUNT = round(np.prod(GRID) * FRACTION)
CASES = ("casing_base", "lower_mouth_tip", "north_face_crossing_plan_with_u0",
         "north_face_crossing_full", "central_dark_block_as_belzoni_roof")


def trace(box, yaw, shift, g, q, power, transport):
    x, y, bottom, top, wx, wy = box
    lo = np.array([x - wx / 2, y - wy / 2, bottom])
    hi = np.array([x + wx / 2, y + wy / 2, top])
    step = (hi - lo) / GRID
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    rotation = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    e, n = [a.ravel()[g["index"]] for a in power.rays(q)[:2]]
    directions = power.mm(np.stack([e, n, np.ones(len(e))], axis=1), rotation.T)
    origins = np.array([det for det, _, _ in transport.detector(q, True)]) - shift
    origins = power.mm(origins, rotation.T)[g["sector"]]
    relative_min = g["hi"] - g["cap"]
    relative_max = g["hi"]
    planes = [lo[j] + step[j] * np.arange(1, size) for j, size in enumerate(GRID)]
    crossings = []
    for j, pos in enumerate(planes):
        speed = directions[:, j, None]
        offset = pos - origins[:, j, None]
        time = np.divide(offset, speed, out=np.full_like(offset, np.inf), where=speed != 0)
        crossings.append(np.clip(time, relative_min[:, None], relative_max[:, None]))
    cuts = np.sort(np.column_stack([relative_min, relative_max, *crossings]), axis=1)
    widths = np.diff(cuts, axis=1)
    ray, segment = np.nonzero(widths > 1.0e-12)
    t = cuts[ray, segment] + widths[ray, segment] / 2
    xyz = origins[ray] + directions[ray] * t[:, None]
    index = np.floor((xyz - lo) / step).astype(int)
    assert np.all((index >= 0) & (index < GRID))
    column = np.ravel_multi_index(index.T, GRID)
    matrix = coo_matrix((widths[ray, segment], (ray, column)),
                        shape=(len(e), np.prod(GRID))).tocsr()
    np.testing.assert_allclose(matrix @ np.ones(np.prod(GRID)), g["cap"],
                               atol=1e-10, rtol=0)
    return matrix


def check_cell(matrix, row, g, q, z, law):
    _, _, b, angle, delta, _ = row
    x, y, lo, hi, wx, wy = b[0]
    step = np.array([wx, wy, hi - lo]) / GRID
    sample = (1, 2, 12)
    corner = np.array([x - wx / 2, y - wy / 2, lo]) + step * sample
    middle = corner + step / 2
    box = np.array([[middle[0], middle[1], corner[2], corner[2] + step[2],
                     step[0], step[1]]])
    expected = matrix[:, np.ravel_multi_index(sample, GRID)].toarray().ravel()
    direct = np.concatenate([
        z.heights(q, det, delta, box, np.array([angle]), 0, 1.0)[0][0].ravel()[
            g["index"][g["sector"] == j]
        ] for j, (det, _, _) in enumerate(law.detector(q, True))
    ])
    assert direct.max() > 0
    np.testing.assert_allclose(expected, direct, atol=1e-10, rtol=0)


def visibility(row, z, order=512):
    _, _, b, yaw, shift, _ = row
    x, y, bottom, top, wx, wy = b[0]
    angle = np.radians(yaw)
    c, s = np.cos(angle), np.sin(angle)
    u = (np.arange(order) + 0.5) / order - 0.5
    px = x + wx * u[:, None]
    py = y + wy * u[None, :]
    east = c * px - s * py + shift[0]
    north = s * px + c * py + shift[1]
    base = bottom + shift[2]
    roof = top + shift[2]
    ext = max(abs(east).max(), abs(north).max()) + z.BATTER * roof
    assert base > z.APP[2] and ext < z.SIDE
    half_diagonal = np.hypot(wx, wy) / (2 * order)
    volume = wx * wy * (top - bottom)
    radius = np.tan(np.radians(35))

    def row(distance):
        near = np.maximum(0, distance - half_diagonal)
        far = distance + half_diagonal
        visible = [float(wx * wy * np.clip(roof - np.maximum(base, d / radius + z.APP[2]),
                                           0, roof - base).mean())
                   for d in [far, near]]
        return {"visible_box_m3": visible,
                "minimum_air_m3": [max(0.0, v - (1 - FRACTION) * volume) for v in visible]}

    east -= z.APP[0]
    north -= z.APP[1]
    point = row(np.hypot(east, north))
    sample = np.minimum.reduce([np.hypot(east - e, north - n) for e in [-0.6096, 0, 0.6096]
                                for n in [-0.6096, 0, 0.6096]])
    half_width = 0.9144
    square = np.hypot(np.maximum(0, abs(east) - half_width),
                      np.maximum(0, abs(north) - half_width))
    return {"floor_cells_per_axis": order, "point": point, "nine_point_union": row(sample),
            "continuous_square_union": row(square)}


def withheld(inputs, k, data, signal):
    import zed_limit as limits
    record = json.loads((inputs / "mask9.json").read_text())
    mask = np.zeros(len(data["b"]), bool)
    mask[record["tests"]["trigger/" + k]["cells"]] = True
    r = data["r"]
    result = {"training": int((~mask).sum()), "test": int(mask.sum()),
              "raw_null": float(np.sum(r[mask]**2)),
              "raw_candidate": float(np.sum((r - signal)[mask]**2))}
    for kind, cap in [("north", None), ("quad", 0.15), ("quad", None)]:
        fit = limits.compare(limits.design(data, mask, kind), r, signal, cap)
        result[kind + ("_15pct" if cap else "")] = {
            name: fit[name] for name in ["loss_signal", "loss_null", "gain_injected", "control"]}
        result[kind + ("_15pct" if cap else "")]["corrections"] = fit["fits"]
    return result


def score(signal, data, power):
    r = data["r"]
    out = {}
    for kind in ("raw", "north", "quad"):
        U = data["nuisance"][kind]
        s = power.residual(signal, U)
        residual = power.residual(r, U)
        out[kind] = float(s @ (s - 2 * residual))
    return out


def starting_shapes():
    z = np.indices(GRID)[2].ravel()
    yield "bottom", z < 14
    yield "top", z >= 6
    yield "middle", (z >= 3) & (z < 17)


def components(shape):
    cc, count = label(shape.reshape(GRID))
    volumes = np.bincount(cc.ravel(), minlength=count + 1)[1:]
    return {"air_components": int(count), "largest_air_component_cells": int(volumes.max())}


def slope(lengths, signal, residual, cap, footprint, adjoint, change):
    epsilon = 1.0e-4
    right = np.minimum(lengths + epsilon, cap)
    left = np.maximum(lengths - epsilon, 0.0)
    derivative = (change(right) - change(left)) / (right - left)
    return footprint.T @ (adjoint(signal - residual) * derivative)


def relaxed_seed(start, evaluate, footprint, adjoint, change, residual):
    x = start.astype(float)
    best, lengths, signal = evaluate(x)
    for move in range(40):
        gradient = slope(lengths, signal, residual, evaluate.cap, footprint, adjoint, change)
        corner = np.zeros_like(x)
        corner[np.argsort(gradient, kind="stable")[:COUNT]] = 1.0
        chosen = x
        for step in (0.025, 0.1, 0.25, 0.5):
            trial = (1 - step) * x + step * corner
            value, newlengths, newsignal = evaluate(trial)
            if value < best - 1.0e-9:
                chosen, best, lengths, signal = trial, value, newlengths, newsignal
        if chosen is x:
            break
        x = chosen
    np.testing.assert_allclose(x.sum(), COUNT, atol=1e-10)
    binary = np.zeros_like(x, dtype=bool)
    binary[np.argsort(-x, kind="stable")[:COUNT]] = True
    return binary, best, move + 1


def greedy(start, evaluate, footprint, adjoint, change, residual):
    x = start.copy()
    best, lengths, signal = evaluate(x)
    nsteps = 0
    for _ in range(20):
        gradient = slope(lengths, signal, residual, evaluate.cap, footprint, adjoint, change)
        add = np.flatnonzero(~x)
        drop = np.flatnonzero(x)
        add = add[np.argsort(gradient[add], kind="stable")]
        drop = drop[np.argsort(-gradient[drop], kind="stable")]
        chosen = x
        for k in (1, 4, 16, 48):
            trial = x.copy()
            trial[add[:k]] = True
            trial[drop[:k]] = False
            assert trial.sum() == COUNT
            value, newlengths, newsignal = evaluate(trial)
            if value < best - 1.0e-9:
                chosen, best, lengths, signal = trial, value, newlengths, newsignal
        if chosen is x:
            break
        nsteps += 1
        x = chosen
    return best, x, nsteps


def projection(params, row, q, data, tables, modules):
    z, reg, measure, law = modules
    _, key, b, angle, delta, _ = row
    geom = reg.prepare(b, angle, delta, q, True, 0.0, data)
    g, stuff, fraction = measure.response(geom, data, q, 2.2, tables)
    matrix = trace(b[0], angle, delta, g, q, z, law)
    check_cell(matrix, row, g, q, z, law)
    indices = slice(None)
    def change(length):
        return measure.change(g, stuff, indices, length[:, None])[0][:, 0]

    forward, backward, _ = reg.projector(g, data, "raw")
    np.testing.assert_allclose(change(np.zeros(len(g["cap"]))), 0.0, atol=2e-12)
    full = change(g["cap"])
    np.testing.assert_allclose(change(matrix @ np.ones(np.prod(GRID))), full, atol=5e-12)
    guess = np.linspace(-1.0, 1.0, len(data["r"]))
    np.testing.assert_allclose(z.mm(guess, forward(full)), z.mm(backward(guess), full), atol=1e-9)
    def predict(shape):
        lengths = matrix @ shape.astype(float)
        assert (lengths <= g["cap"] + 1e-9).all()
        return lengths, forward(change(lengths))

    fixed = np.concatenate([
        z.heights(q, det, delta, b, np.array([angle]), 5, FRACTION)[0][0].ravel()[
            g["index"][g["sector"] == j]
        ] for j, (det, _, _) in enumerate(law.detector(q, True))
    ])
    fixed_prediction = forward(change(fixed))
    archived = json.loads((params.inputs / f"transport{q}.json").read_text())
    assert archived["q"] == q
    archive_row = next(x for x in archived["maps"]["trigger"]["rows"] if x["box"] == key)
    archived_signal = np.sqrt(data["b"]) * archive_row["scores"]["L3_2.2"]["fraction_by_bin"]
    np.testing.assert_allclose(fixed_prediction, archived_signal, atol=3e-7, rtol=1e-6)
    return g, matrix, predict, forward, backward, change, fixed_prediction


def run(params):
    sys.path.insert(0, str(params.tools))
    import zed_counts as z
    import zed_measured as measure
    import zed_registration as reg
    import zed_transport as law
    data = z.dataset(params.inputs / "directions.csv")
    tables = law.load_tables(params.tables, False)
    params.coverage = params.inputs / "coverage.json"
    cases = {row[1]: row for row in reg.rows(params) if row[0] == "137" and row[-1]}
    modules = z, reg, measure, law
    output = {"method": "Exploratory binary cuboids, finite trigger model, L3+C, 2.2 g/cm3, 2 degree blur",
              "grid_xyz": GRID, "air_cells": COUNT, "fraction_air": FRACTION,
              "observations": {"bins": len(data["b"]), "measured": int(data["seen"].sum()),
                               "printed_expectation": int(data["b"].sum())},
              "checks": ["all-air chord additivity", "single cuboid vs slab tracer",
                         "zero chord is zero excess", "forward/adjoint dots",
                         "fixed five-layer prediction vs archived prediction"],
              "inputs_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in
                               [params.coverage, params.inputs / "directions.csv", params.registrations,
                                *(params.tables / k for k in (*law.FILES, *law.DATA))]},
              "fit": {}, "verification": {}}
    choices = {}
    for key in params.cases:
        g, matrix, predict, forward, backward, change, fixed = projection(
            params, cases[key], 3, data, tables, modules)
        start = dict(starting_shapes())
        options = {n: score(predict(x)[1], data, z) for n, x in start.items()}
        record = {"active_rays": len(g["cap"]), "box_volume_m3": g["volume"],
                  "geometry": {"box_center_local_xy": cases[key][2][0, :2].tolist(),
                               "box_bottom_top_local_z": cases[key][2][0, 2:4].tolist(),
                               "box_width_local_xy": cases[key][2][0, 4:].tolist(),
                               "yaw_deg": cases[key][3], "translation_enu_m": cases[key][4].tolist()},
                  "ideal_35_degree_geometry": visibility(cases[key], z),
                  "air_volume_m3": g["volume"] * FRACTION, "fixed_delta": score(fixed, data, z),
                  "start_delta": options, "candidates": {}}
        for kind in ("north", "quad"):
            U = data["nuisance"][kind]
            residual = z.residual(data["r"], U)
            def evaluate(x):
                lengths, unprojected = predict(x)
                s = z.residual(unprojected, U)
                return float(s @ (s - 2 * residual)), lengths, s

            evaluate.cap = g["cap"]
            def adjoint(x):
                return backward(z.residual(x, U))

            trial = start.copy()
            if kind == "quad":
                trial["optimized_north"] = choices[key, "north"]
            seed = min(trial, key=lambda n: evaluate(trial[n])[0])
            rounded, relaxed_value, relaxed_steps = relaxed_seed(
                trial[seed], evaluate, matrix, adjoint, change, residual)
            trial["rounded_relaxation"] = rounded
            candidates = {
                name: greedy(trial[name], evaluate, matrix, adjoint, change, residual)
                for name in [seed, "rounded_relaxation"]
            }
            chosen = min(candidates, key=lambda name: candidates[name][0])
            val, x, steps = candidates[chosen]
            assert x.sum() == COUNT
            choices[key, kind] = x
            record["candidates"][kind] = {"seed": seed, "chosen": chosen, "steps": steps,
                    "relaxed_delta": relaxed_value, "relaxed_steps": relaxed_steps,
                    "delta": score(predict(x)[1], data, z),
                    "air_indices_c_order": np.flatnonzero(x).tolist(), **components(x)}
        output["fit"][key] = record
        print(key, {name: v["delta"] for name, v in record["candidates"].items()}, flush=True)
    for q in params.replay:
        for key in params.cases:
            g, _, predict, _, _, _, fixed = projection(params, cases[key], q, data, tables, modules)
            result = {"fixed_delta": score(fixed, data, z), "active_rays": len(g["cap"]),
                      "candidate_delta": {k: score(predict(choices[key, k])[1], data, z)
                                          for k in ("north", "quad")}}
            if q == 9:
                try:
                    result["quad_candidate_withheld"] = withheld(
                        params.inputs, key, data, predict(choices[key, "quad"])[1])
                except AssertionError as exc:
                    raise RuntimeError(f"Failed withheld-fit verification for {key}") from exc
            output["verification"][f"{key}/{q}"] = result
            print(key, q, result["candidate_delta"], flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tools", "inputs", "registrations", "tables", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cases", choices=CASES, default=CASES, nargs="+")
    parser.add_argument("--replay", type=int, choices=(5, 9), default=[5, 9], nargs="+")
    args = parser.parse_args()
    result = run(args)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
