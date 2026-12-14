"""Single-ray attenuation benchmarks for a limestone column.

No Giza detector counts are read. Inputs are two public PDG range tables,
and L3+C measured surface flux tables. The conditional middle-box geometry
is embedded for standalone reproduction. See source_ledger.md for provenance.
"""
from bisect import bisect_right
from itertools import product
from math import atan, cos, degrees, exp, expm1, fsum, hypot, log, log10, log1p, radians, sqrt, tan
from pathlib import Path
import csv
import json

HERE = Path(__file__).resolve().parent
STONE_TABLE = HERE / "muE_calcium_carbonate.txt"
IRON_TABLE = HERE / "muE_iron_Fe.txt"
MUON_MASS = 0.10565839  # GeV/c^2
AIR_VERTICAL_M = 14.0
IRON_VERTICAL_M = 1.2
IRON_RHO = 7.874

# Reported 137 m movie geometry, 20 m height and proportionally scaled widths.
# Order is local x, y, bottom, top, width along x, width along y, in metres.
# https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686373831
MIDDLE_LAYOUT = (-0.57, 16.67, 4.95, 24.95, 10.69935484, 8.86709677)
TRANSLATIONS = {"base": (0.0, 0.0, 0.0), "tip": (-5.19, -4.36, 3.22)}


def range_table(path):
    ranges = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) < 9:
            continue
        try:
            kinetic = float(fields[0]) / 1000
            column = float(fields[8])
        except ValueError:
            continue
        if kinetic > 0.01:
            ranges.append((kinetic, column))
    assert all(a < b and x < y for ((a, x), (b, y)) in zip(ranges, ranges[1:]))
    return tuple(zip(*ranges))


def log_interp(query, x, y):
    idx = bisect_right(x, query)
    if idx == len(x) and query == x[-1]:
        return y[-1]
    if idx == 0 or idx >= len(x):
        raise ValueError(f"Range interpolation out of bounds at {query:g}")
    a, b = idx - 1, idx
    proportion = log(query/x[a])/log(x[b]/x[a])
    return y[a]*exp(proportion*log(y[b]/y[a]))


STONE = range_table(STONE_TABLE)
IRON = range_table(IRON_TABLE)


def gaisser_guan(e, c):
    """Differential in total energy, Guan et al., Eqs. 2-3 and Tab. 1."""
    shoulder = 0.102573
    c_star = sqrt((c*c + shoulder*shoulder - 0.068287*c**0.958633 + 0.0407253*c**0.817285)
                  / (1 + shoulder*shoulder - 0.068287 + 0.0407253))
    soft = e + 3.64/c_star**1.29
    hadron = 1/(1 + 1.1*e*c_star/115) + 0.054/(1 + 1.1*e*c_star/850)
    return 0.14*soft**-2.7*hadron


def reyna(e, c):
    """Reyna's differential momentum spectrum times d(momentum)/d(energy)."""
    p = sqrt(e*e - MUON_MASS*MUON_MASS)
    momentum = p*c
    x = log10(momentum)
    spectral_polynomial = 0.2455 + x*(1.288 + x*(-0.2555 + 0.0209*x))
    return 0.00253*c**3*momentum**(-spectral_polynomial)*e/p


def bogdanova(e, c):
    """Differential momentum flux, Eq. 1, with momentum transformed to energy."""
    p = sqrt(e*e - MUON_MASS*MUON_MASS)
    return 18/(p*c+145)*(p+2.7/c)**-2.7*(p+5)/(p+5/c)*e/p


SPECTRA = {"guan": gaisser_guan, "reyna": reyna, "bogdanova": bogdanova}


def read_l3c():
    tables = {}
    with (HERE / "l3c_tables.csv").open() as source:
        for row in csv.DictReader(source):
            angle = float(row["cos_low"]), float(row["cos_high"])
            lo = float(row["p_low_gev_c"])
            hi = float(row["p_high_gev_c"])
            representative = float(row["p_representative_gev_c"])
            mean = float(row["flux_times_p_cubed"])/representative**3
            syst = float(row["syst_percent"])/100
            tables.setdefault(angle, []).append((lo, hi, mean, syst))
    return tables


L3C = read_l3c()


def momentum(e):
    return sqrt(e*e-MUON_MASS*MUON_MASS)


def within_bin_fraction(low, high, a, b, exponent):
    low, high = max(low, a), min(high, b)
    if low >= high:
        return 0.0
    if exponent == 0:
        return (high-low)/(b-a)
    return (low**-2-high**-2)/(a**-2-b**-2)


def integrate_measured(lo, hi, angle, exponent=3):
    rows = L3C[angle]
    terms = [(b-a)*mean*within_bin_fraction(lo, hi, a, b, exponent) for a,b,mean,_ in rows]
    return fsum(terms), fsum(term*r[-1] for term,r in zip(terms,rows))


def l3c_transfer(e_solid, e_air, c, dp):
    """Fold the reported bin-averaged flux, with two partial-bin models."""
    angle = next(s for s in L3C if s[0] <= c <= s[1])
    p_solid, p_air = momentum(e_solid), momentum(e_air)
    if p_air < L3C[angle][0][0]:
        return {"available": False, "cosine_bin": angle}
    p_end = L3C[angle][-1][1]
    base, base_err = integrate_measured(p_solid, p_end, angle)
    extra, extra_err = integrate_measured(p_air, p_solid, angle)
    const_base, _ = integrate_measured(p_solid, p_end, angle, 0)
    const_extra, _ = integrate_measured(p_air, p_solid, angle, 0)
    return {
        "available": True, "cosine_bin": angle,
        "relative_excess": extra/base,
        "effective_rock_power": log1p(extra/base)/dp,
        "partial_bin_piecewise_constant_excess": const_extra/const_base,
        "all_bin_syst_endpoints_stress_only": [(extra-extra_err)/(base+base_err),
                                               (extra+extra_err)/(base-base_err)],
    }



def intensity(law, lo, c, steps=256):
    """Simpson quadrature on log-energy, including the Jacobian E."""
    a = log(lo)
    b = log(2000.0)
    step = (b-a)/steps

    def integrand(i):
        e = exp(a+i*step)
        return e*law(e, c)

    odd = fsum(integrand(i) for i in range(1, steps, 2))
    even = fsum(integrand(i) for i in range(2, steps, 2))
    return step/3*(integrand(0) + 4*odd + 2*even + integrand(steps))


def column_threshold(rock_column, zenith_cos, iron):
    """Kinetic energy in GeV at surface and at the iron entrance."""
    t_exit = 0.0
    if iron:
        iron_column = IRON_VERTICAL_M*IRON_RHO*100/zenith_cos
        t_exit = log_interp(iron_column, IRON[1], IRON[0])
        rock_column += log_interp(t_exit, STONE[0], STONE[1])
    return log_interp(rock_column, STONE[1], STONE[0]), t_exit


def power_law(air_fraction, p):
    return expm1(-p*log1p(-air_fraction))


def rock_benchmark(slant_m, zenith_deg, rho, iron, vertical_air_m=AIR_VERTICAL_M, steps=256):
    c = cos(radians(zenith_deg))
    air_m = vertical_air_m/c
    column_solid = 100*rho*slant_m
    column_air = 100*rho*(slant_m-air_m)
    t_solid, t_exit = column_threshold(column_solid, c, iron)
    t_air, _ = column_threshold(column_air, c, iron)
    # The range table uses kinetic energy. Surface parameterizations use total energy.
    e_solid, e_air = t_solid+MUON_MASS, t_air+MUON_MASS
    w_solid = column_solid/100
    w_air = column_air/100
    dp = log(w_solid/w_air)
    transfer = {}
    for name, law in SPECTRA.items():
        f_solid = intensity(law, e_solid, c, steps)
        f_air = intensity(law, e_air, c, steps)
        transfer[name] = {
            "relative_excess": f_air/f_solid-1,
            "baseline_intensity_cm2_s_sr": f_solid,
            "effective_rock_power": log(f_air/f_solid)/dp,
            "surface_cosine_factor_at_solid_threshold": f_solid/intensity(law, e_solid, 1, steps),
        }
    transfer["L3C_PDG"] = l3c_transfer(e_solid, e_air, c, dp)
    transfer["el_bedewi_2_09_in_energy"] = {
        "relative_excess": expm1(2.09*log(e_solid/e_air)),
        "both_thresholds_within_50_to_70_gev": 50 <= e_air <= e_solid <= 70,
        "effective_rock_power": 2.09*log(e_solid/e_air)/dp,
        "surface_cosine_factor_at_solid_threshold": c**-0.02,
    }
    # These empirical fits use different observables and only contextualize the model.
    transfer["trento_guide_to_the_eye"] = {
        "relative_excess": expm1(1.5*log((w_solid+10)/(w_air+10))),
        "overburden_treated_as_vertical_for_reference_only": True,
    }
    transfer["kimballton_angular_integrated_vertical_flux"] = {
        "relative_excess": expm1(1.91*dp + (w_solid-w_air)/1483),
        "quoted_parameter_endpoint_scenarios": [
            expm1(p*dp + (w_solid-w_air)/x0)
            for p, x0 in ((1.91-0.44, 1483+552), (1.91+0.44, 1483-552))
        ],
        "both_columns_within_fit_range_292_to_377_mwe": 292 <= w_air <= w_solid <= 377,
        "overburden_treated_as_vertical_for_reference_only": True,
    }
    return dict(
        zenith_deg=zenith_deg, stone_density_g_cm3=rho, iron=iron,
        slant_m=slant_m, vertical_air_crossed_m=vertical_air_m, slant_air_m=air_m,
        rock_column_solid_mwe=w_solid, rock_column_air_mwe=w_air,
        initial_total_energy_solid_gev=e_solid, initial_total_energy_air_gev=e_air,
        preshield_residual_kinetic_gev=t_exit,
        depth_power_2_1=power_law(air_m/slant_m, 2.1),
        depth_power_2=power_law(air_m/slant_m, 2),
        depth_power_2_2_tanaka=power_law(air_m/slant_m, 2.2),
        depth_power_2_1_plus_4m_slant_rock_equivalent=power_law(air_m/(slant_m+4), 2.1),
        transfer=transfer,
    )


def center_ray(east_slope, north_slope, detector_z=0.0):
    e0, n0 = 15.5, 4.0
    base = 215.3/2
    inward_slope = 1/tan(radians(53+10/60))
    zmax = 136.4-detector_z
    for offset, direction in ((e0, east_slope), (n0, north_slope)):
        for side in (-1, 1):
            m = inward_slope+side*direction
            if m > 0:
                zmax = min(zmax, (base-inward_slope*detector_z-side*offset)/m)
    horizontal_per_rise = hypot(east_slope, north_slope)
    zenith = degrees(atan(horizontal_per_rise))
    return zmax*hypot(1, horizontal_per_rise), zenith


def middle_rays(layout, shifts):
    x, y, zlo, zhi, dx, dy = layout
    for name, (e, n, z) in shifts.items():
        center_vertical = (zlo+zhi)/2 + z
        east_slope = (y+e-15.5)/center_vertical
        north_slope = (-x+n-4.0)/center_vertical
        # A midpoint ray is centered in all coordinates at this height.
        # The intersection is symmetric and clipped by the narrowest side.
        half_rise = min((zhi-zlo)/2, dy/(2*abs(east_slope)), dx/(2*abs(north_slope)))
        assert zlo+z >= 0
        layer = (zhi-zlo)/5
        air = 0.0
        for i in range(5):
            mid = (i-2)*layer
            air += max(0, min(half_rise, mid+0.35*layer)-max(-half_rise, mid-0.35*layer))
        slant, zenith = center_ray(east_slope, north_slope)
        yield name, rock_benchmark(slant, zenith, 2.2, True, air)


def main():
    output = {"grid": [], "nominal_apex_axis": {}}
    for depth, zenith, density, iron in product((90, 110, 130, 150, 170), (0, 20, 35), (1.7, 1.9, 2.2, 2.6), (False, True)):
        output["grid"].append(rock_benchmark(depth, zenith, density, iron))
    for rise in (25, 30, 40):
        slant, zenith = center_ray(-15.5/rise, -4.0/rise)
        output["nominal_apex_axis"][str(rise)] = rock_benchmark(slant, zenith, 2.2, True)
    output["conditional_movie_middle"] = dict(middle_rays(MIDDLE_LAYOUT, TRANSLATIONS))
    output["fixed_energy_35deg_to_vertical"] = {
        str(e): dict({name: intensity(law, e, cos(radians(35)))/intensity(law, e, 1) for name, law in SPECTRA.items()},
                     el_bedewi=cos(radians(35))**-0.02, simple_cosine_squared=cos(radians(35))**2)
        for e in (40, 50, 60, 70, 100)
    }
    output["fixed_energy_L3C_cos_0_750_to_0_825_vs_0_975_to_1_000"] = {
        str(e): (integrate_measured(momentum(e), 3000, (0.750, 0.825))[0]
                 / integrate_measured(momentum(e), 3000, (0.975, 1.000))[0])
        for e in (40, 50, 60, 70, 100)
    }
    first_angle = (0.975, 1.000)
    reference_row = L3C[first_angle][4]
    assert reference_row[:2] == (50, 58.5)
    integral, _ = integrate_measured(50, 58.5, first_angle)
    assert abs(integral - 8.5*0.257/54.04**3) < 1e-12
    probe = rock_benchmark(90, 35, 1.7, True)
    fine = rock_benchmark(90, 35, 1.7, True, steps=1024)
    for law in SPECTRA:
        assert abs(probe["transfer"][law]["relative_excess"] - fine["transfer"][law]["relative_excess"]) < 1e-5
    empty = rock_benchmark(130, 20, 2.2, True, vertical_air_m=0.001)
    assert 0 < empty["transfer"]["reyna"]["relative_excess"] < 0.0001
    assert len(output["grid"]) == 120
    (HERE/"results.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
