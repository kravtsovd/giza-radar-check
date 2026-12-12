"""Reconstruct the calibration chain from the published summaries. No signals are simulated."""
from pathlib import Path
import json
import math
import sys

ROOT = Path(__file__).resolve().parent
PAPER = 'https://doi.org/10.1016/j.ndteint.2023.102809'
GRANITE = 'https://doi.org/10.1038/s41598-026-54151-6'


def block(index, measured, spread, n, adopted, shown):
    # fixing the imaged time prevents the apparent depth from serving as its own independent ruler.
    implied = 2 * shown / adopted
    return dict(block=index, surface_shear_m_s=measured, spread_m_s=spread, n=n,
                image_speed_m_s=adopted, image_m=shown, implied_round_trip_us=implied * 1e6,
                speed_markup_pct=100 * (adopted / measured - 1),
                depth_at_surface_speed_m=measured * implied / 2,
                shift_mm=(measured * implied / 2 - shown) * 1000,
                speed_spread_only_mm=1000 * spread * implied / 2,
                wavelength_at_25_khz_m=adopted / 25_000)


def compute():
    p = json.loads((ROOT / 'protocol.json').read_text())
    weighted = sum(s * n for s, _, n in p['rows']) / sum(n for _, _, n in p['rows'])
    mon = p['figure6']['one_way_depth_m']
    assert mon == 1.34 and round(weighted) == 3035
    # p3 gives an echo time and the speed obtained using a known reflector. They are dependent.
    times = (14.22, .08)
    direct, alternate = .112, .111
    thickness = direct * times[0] / 2
    hold = alternate * times[0] / 2
    return {
        'scope': 'A reading of the printed numbers. It uses no raw waveforms. Depth equals half the round-trip travel time times speed.',
        'sources': {
            'limestone': dict(doi=PAPER, pdf='https://mediatum.ub.tum.de/download/1854115/1854115.pdf',
                              pdf_sha256='1f6d3d6f2f2037fd44ddc9f63676440207bf9a14fbf9318b2f111a4d854c113b',
                              locations='pp. 3-4, table 1, p. 6 and appendix B. Visible back surfaces guided imaging speeds.'),
            'granite': dict(doi=GRANITE, locations='Table 1, velocity calibration, figure 6 and table 3. See protocol.json.'),
            'fusion': 'https://doi.org/10.1038/s41598-025-91115-8'
        },
        'shear': [block(3, 1670, 152, 8, 1800, .87), block(4, 2039, 270, 41, 2040, .80)],
        'caveat': 'Surface deterioration can slow the measured wave. The refit is a sensitivity check. The inferred times are not reported arrival picks. Spread here is not a confidence interval.',
        'electromagnetic': dict(known_reflector_time_ns=times[0], spread_ns=times[1],
                                calibrated_m_ns=direct, second_calibration_m_ns=alternate,
                                recomposed_thickness_m=thickness, with_second_speed_m=hold,
                                difference_mm=1000 * (hold - thickness),
                                time_spread_alone_mm=direct * times[1] * 500,
                                image_slice_time_ns=[15.24, 16.83],
                                image_slice_depth_m=[direct * t / 2 for t in (15.24,16.83)],
                                model_permittivity=7.11,
                                speed_from_model_m_ns=.299792458 / math.sqrt(7.11),
                                limit='Both speeds come from calibration on known distances. The product cannot independently validate the first distance.'),
        'granite': dict(weighted_speed_m_s=weighted, imaging_speed_m_s=p['adopted_m_s'],
                        ultrasonic_depth_m=mon, implied_us=2e6 * mon / p['adopted_m_s'],
                        agreement_m=p['figure6']['laser_agreement_m'], laser_m=None,
                        limit='The laser comparison is reported as agreement within 30 mm. No separate laser reading is supplied.'),
        'boundary': 'The 3800 m/s compressional speed in appendix B is a simulation parameter. None of these contact observations measures a wave speed along a deep Khafre path.'
    }


if __name__ == '__main__':
    out = compute()
    assert abs(out['shear'][0]['shift_mm'] + 62.8333333333) < 1e-7
    assert math.isclose(out['electromagnetic']['recomposed_thickness_m'], .79632)
    if len(sys.argv) == 2 and sys.argv[1] == '--check':
        assert json.loads((ROOT / 'field_scale.json').read_text()) == out
        print('Field scales verified.')
    elif len(sys.argv) == 1:
        print(json.dumps(out, indent=2, allow_nan=False))
    else:
        raise SystemExit('Use --check or no arguments.')

