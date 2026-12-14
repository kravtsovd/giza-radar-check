"""Sample mapped relief over geodetic and seismic controls at Gran Sasso."""
import argparse
from io import BytesIO
import json
import math
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.optimize import root

HERE = Path(__file__).resolve().parent
WCS = 'https://tinitaly.pi.ingv.it/TINItaly_1_1/wcs?service=WCS&version=2.0.1&request=GetCoverage&coverageId=TINItaly_1_1__tinitaly_dem&format=image%2Ftiff&subset=E%28870000%2C880650%29&subset=N%284703300%2C4715200%29'
GEOID = 'https://cdn.proj.org/us_nga_egm96_15.tif'
OPERA_XYZ = (4582167.465, 1106521.805, 4283602.714)
OSM_IDS = (24389234, 362100840)
OSM_API = 'https://api.openstreetmap.org/api/0.6/way/{}/full'
SEMIMAJOR = 6378137.0
E2 = 0.00669438002290  # GRS80, also adequate for metre-resolution WGS84 samples.


def read_tiff(url, path, byte_limit):
    if path:
        blob = Path(path).read_bytes()
    else:
        with urlopen(url, timeout=30) as response:
            blob = response.read(byte_limit + 1)
    if len(blob) > byte_limit:
        raise ValueError('TIFF exceeds expected byte limit')
    return Image.open(BytesIO(blob))


def utm32(lon, lat):
    p, l = map(math.radians, (lat, lon - 9))
    ep = E2 / (1 - E2)
    t, c = math.tan(p)**2, ep * math.cos(p)**2
    v, z = SEMIMAJOR / (1 - E2 * math.sin(p)**2)**0.5, math.cos(p) * l
    m = SEMIMAJOR * (
        (1 - E2 / 4 - 3 * E2**2 / 64 - 5 * E2**3 / 256) * p
        - (3 * E2 / 8 + 3 * E2**2 / 32 + 45 * E2**3 / 1024) * math.sin(2 * p)
        + (15 * E2**2 / 256 + 45 * E2**3 / 1024) * math.sin(4 * p)
        - 35 * E2**3 / 3072 * math.sin(6 * p)
    )
    x = 500000 + .9996 * v * (z + (1 - t + c) * z**3 / 6 + (5 - 18 * t + t*t + 72*c - 58*ep) * z**5 / 120)
    y = .9996 * (m + v * math.tan(p) * (z*z / 2 + (5-t+9*c+4*c*c) * z**4 / 24 + (61-58*t+t*t+600*c-330*ep) * z**6 / 720))
    return np.array([x, y])


def lonlat(e, n):
    location = np.array([e, n])
    solution = root(lambda ll: (utm32(*ll) - location) / 100000, (13.57, 42.45))
    if not solution.success:
        raise ValueError(solution.message)
    return solution.x


def geodetic(x, y, z):
    rho = math.hypot(x, y)
    p = math.atan2(z, rho * (1 - E2))
    for _ in range(8):
        v = SEMIMAJOR / (1 - E2 * math.sin(p)**2)**0.5
        p = math.atan2(z + E2 * v * math.sin(p), rho)
    return math.degrees(math.atan2(y, x)), math.degrees(p), rho / math.cos(p) - v


def dms(d, m, s):
    return d + m / 60 + s / 3600


def ll_seconds(latmin, latsec, lonmin, lonsec):
    return dms(13, lonmin, lonsec), dms(42, latmin, latsec)


# De Luca et al. (1998) Table 2, 1993 station positions and southwest entrance chainages.
SEISMIC = [
    ('R1', 750, 25, 4.8, 32, 24), ('E1', 1450, 25, 12, 32, 38.4),
    ('E2', 2530, 25, 30.1, 32, 55.4), ('R3', 3020, 25, 38.8, 33, 4.7),
    ('E3', 3540, 25, 52.3, 33, 19.1), ('E4', 4100, 26, 7.7, 33, 35),
    ('R5', 5060, 26, 31.8, 34, 1.8), ('E5', 5650, 26, 47.2, 34, 18.5),
    ('M1', 7000, 27, 21.8, 34, 55.5), ('M2', 7680, 27, 39.1, 35, 14.6),
    ('M3', 8320, 27, 55.2, 35, 32.1), ('L1', 9050, 28, 1.2, 35, 49.2),
    ('L2', 9560, 28, 14.4, 36, 3.3),
]


def mapped_roads(dem_height, osm_dir):
    # The engineers' Figure 24 profile has exact portal labels and only an
    # approximate line between them. XY below are from the 1265x1800 PDF render.
    route_x = np.array([147,344,540,639,736,835,931,1029,1148])
    route_y = np.array([279,277,276,276,278,280,282,284,286])
    axis_y = np.array([128,177,226,275])
    axis_m = np.array([2500,2000,1500,1000])
    elevation = np.polyval(np.polyfit(axis_y,axis_m,1),route_y)
    elevation[[0,-1]] = [958,889]
    result = {
        'source_osm_attribution': '© OpenStreetMap contributors, ODbL, geometries queried 2026-12-14',
        'vertical_source': 'P. Lunardi (1980), Fig. 24 PDF p.18, geotech-fr.org/sites/default/files/rfg/article/12-1.pdf',
        'engineering_digitization': {'vertical_axis_y_px':axis_y.tolist(),'vertical_axis_m':axis_m.tolist(),
            'road_x_px':route_x.tolist(),'road_y_px':route_y.tolist(),'road_m_rounded':elevation.round(1).tolist(),
            'highest_terrain_crest_px': [768,141], 'highest_terrain_crest_chainage_m_from_km_ticks': round((768-147)*10000/(1130-147)),
            'highest_terrain_crest_m': round(float(np.polyval(np.polyfit(axis_y,axis_m,1),141)),1),
            'terrain_minus_road_cover_crest_m': round((278-141)*500/49,1)},
    }
    for wayid in OSM_IDS:
        url = OSM_API.format(wayid)
        if osm_dir:
            data = (osm_dir / f'work-osm-{wayid}.xml').read_bytes()
        else:
            with urlopen(url, timeout=12) as response:
                data = response.read(500_001)
        if len(data)>500_000:
            raise ValueError('OSM way exceeds expected byte limit')
        tree = ElementTree.fromstring(data)
        nodes = {n.attrib['id']: (float(n.attrib['lon']),float(n.attrib['lat'])) for n in tree.findall('node')}
        way = tree.find('way')
        coords = [nodes[n.attrib['ref']] for n in way.findall('nd')]
        if coords[0][1]>coords[-1][1]:
            coords.reverse()
        xy = np.array([utm32(*ll) for ll in coords])
        native_chain = np.r_[0,np.linalg.norm(np.diff(xy,axis=0),axis=1).cumsum()]
        road_chain = np.arange(0,native_chain[-1],10)
        road_xy = np.array([np.interp(road_chain,native_chain,axis) for axis in xy.T]).T
        ground = dem_height(road_xy)
        road_H = np.interp(road_chain/native_chain[-1], (route_x-route_x[0])/(route_x[-1]-route_x[0]), elevation)
        cover = ground-road_H
        k = int(np.argmax(cover))
        result[str(wayid)] = {'source':url,'osm_way_version':way.attrib['version'],
            'polyline_lon_lat':coords,'mapped_horizontal_length_m':round(float(native_chain[-1]),1),
            'engineering_height_approximation_m_at_maximum':round(float(road_H[k]),1),
            'maximum_vertical_cover_m':round(float(cover[k]),1),
            'maximum_vertical_cover_if_using_960_m_level':round(float(ground.max()-960),1),
            'maximum_cover_chainage_m':int(road_chain[k]), 'maximum_cover_lon_lat':lonlat(*road_xy[k]).round(8).tolist(),
            'samples_250m':[{'chainage_m':int(road_chain[i]),'vertical_cover_m':round(float(cover[i]),1)} for i in range(0,len(cover),25)],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dem', help='Optional local copy of the INGV WCS response')
    parser.add_argument('--geoid', help='Optional local copy of the EGM96 grid')
    parser.add_argument('--osm-dir', type=Path, help='Optional local copies of the two way geometries')
    parser.add_argument('--output', type=Path, default=HERE / 'depth.json')
    args = parser.parse_args()
    dem = read_tiff(WCS, args.dem, 12_000_000)
    np_dem = np.asarray(dem)
    e_step, _, _, e_top, _, n_step, _, n_top, *_ = dem.tag_v2[34264]
    assert e_step == 10 and n_step == -10
    geoid = read_tiff(GEOID, args.geoid, 3_000_000)
    dx, dy, _ = geoid.tag_v2[33550]
    _, _, _, west, north, _ = geoid.tag_v2[33922]
    assert geoid.tag_v2[34735][11] == 2  # PixelIsPoint
    np_geoid = np.asarray(geoid)

    def height(positions):
        e, n = np.array(positions).T
        rows = (n - n_top) / n_step - .5
        columns = (e - e_top) / e_step - .5
        return map_coordinates(np_dem, np.array([rows, columns]), order=1, cval=np.nan)

    def sample(coordinates, level, margin=0):
        pos = utm32(*coordinates)
        surface = float(height([pos])[0])
        answer = {'lon_lat_deg': [round(x, 8) for x in coordinates], 'e_n_utm32_m': [round(x, 2) for x in pos],
                  'reference_height_m': round(level, 2), 'surface_m': round(surface, 2), 'vertical_difference_m': round(surface-level, 2)}
        if margin:
            offset = np.array([(e,n) for n in range(-margin,margin + 1,5) for e in range(-margin,margin + 1,5) if math.hypot(e,n) <= margin])
            slopes = height(offset + pos) - level
            answer.update({'horizontal_test_radius_m': margin, 'horizontal_test_minmax_m': [round(float(slopes.min()),2),round(float(slopes.max()),2)]})
        return answer

    op_l, op_p, op_h = geodetic(*OPERA_XYZ)
    op_N = float(map_coordinates(np_geoid, [[(north - op_p) / dy], [(op_l - west) / dx]], order=1)[0])
    op_H = op_h - op_N
    road = [(name, chain, ll_seconds(*vals)) for name, chain, *vals in SEISMIC]
    road_xy = np.array([utm32(*ll) for _, _, ll in road])
    road_chain = np.array([chain for _, chain, _ in road])
    direction = road_xy[8] - road_xy[7]
    direction /= np.linalg.norm(direction)
    north_side = np.array([-direction[1], direction[0]])
    # Barzaghi et al. Fig. 5 pixels in 1237 x 1600 render. Assumed stable scale and north side.
    # LVD etc. are plan hall centers, not precise detector survey stations.
    road_control_px = np.array([289, 949])
    physical_span = np.linalg.norm(np.array([767,386]) - np.array([749,411])) * 5000 / (981-703)
    fig_scale = physical_span / np.diff(road_control_px)[0]
    center_px = {'A': np.array([518,1075]), 'B': np.array([618,1030]), 'C': np.array([718,976])}
    anchor_c_alternatives = {'front_or_south': [716,1040], 'center': [716,976], 'back_or_north': [716,920]}
    hall_trials = {}
    for label, anchor_px in anchor_c_alternatives.items():
        hall_trials[label] = {}
        for hall, pixel in center_px.items():
            offset = fig_scale * (pixel - np.array(anchor_px))
            estimate = utm32(op_l, op_p) + offset[0] * direction - offset[1] * north_side
            hall_trials[label][hall] = sample(lonlat(*estimate), 963, 50)
    sample_chain = np.arange(road_chain[0], road_chain[-1] + 1, 10)
    road_sim = np.array([np.interp(sample_chain, road_chain, axis) for axis in road_xy.T]).T
    road_H = height(road_sim)
    control_road = [(name, chain, sample(ll, 960, 50)) for name, chain, ll in road]

    # Rounded source height (960 m) is retained. A horizontal tube samples line uncertainty.
    cross_radius = 60
    road_sweep = np.vstack([height(road_sim + north_side*d) - 960 for d in range(-cross_radius,cross_radius+1,10)])
    maximum_idx = int(np.argmax(road_H))
    max_row, max_col = np.unravel_index(int(np.argmax(road_sweep)), road_sweep.shape)
    peak_index = np.unravel_index(np.argmax(np_dem), np_dem.shape)
    peak_pos = np.array([e_top + (peak_index[1] + .5)*e_step, n_top + (peak_index[0] + .5)*n_step])
    peak_ll = lonlat(*peak_pos)
    delta = peak_pos - utm32(op_l, op_p)
    peak_surface = float(np_dem[peak_index])
    peak_gap = peak_surface - op_H
    local_goal = 1400 + op_H
    op_pos = utm32(op_l, op_p)
    delta_ee = np.arange(-500, 501, 10)
    delta_nn = np.arange(-500, 501, 10)
    grid = np.array([(e,n) for n in delta_nn for e in delta_ee])
    goal_h = height(grid + op_pos)
    near_1400 = np.abs(goal_h - local_goal) <= 5
    candidates = grid[near_1400]
    distance_to_band = np.linalg.norm(candidates, axis=1)
    candidate = candidates[np.argmin(distance_to_band)]
    report = {
        'dem_endpoint': WCS, 'surface_grid': 'TINITALY 1.1, 10 m, ITALGEO2005/H national height, UTM 32N', 'egm96_source': GEOID,
        'opera_reference': sample((op_l,op_p), op_H, 30) | {'ecef_m': OPERA_XYZ, 'ellipsoid_h_m': round(op_h, 3), 'egm96_N_m': round(op_N, 3)},
        'ingv_station_gigs': sample((13.572833,42.453167), 960, 30) | {'source': 'https://webservices.ingv.it/fdsnws/station/1/query?net=IV&sta=GIGS&format=text&level=station'},
        'borexino_rounded_reference': sample(ll_seconds(27,10,34,30), 963, 50),
        'macro_rounded_reference': sample(ll_seconds(27,9,34,28), 963, 50),
        'survey_fig5': {'approximate_scale_m_per_pixel': round(fig_scale,3), 'road_control_x_px': road_control_px.tolist(), 'a24_road_bearing_grid_deg': round(math.degrees(math.atan2(*direction)),1), 'hall_center_plot_xy_px': {hall: pt.tolist() for hall,pt in center_px.items()}, 'opera_anchor_alternatives_px': anchor_c_alternatives, 'hall_alternatives': hall_trials},
        'road_station_altitude_m_literal_table2': 960, 'seismic_station_samples': [{'station': p, 'chainage_m': s, **q} for p,s,q in control_road],
        'mapped_roads_historical_vertical_profile': mapped_roads(height,args.osm_dir),
        'road_centerline': {'chainage_min_max_m': [int(sample_chain.min()),int(sample_chain.max())], 'maximum_chainage_m': int(sample_chain[maximum_idx]), 'maximum_cover_m': round(float(road_H[maximum_idx]-960), 2), 'maximum_cover_lon_lat': lonlat(*road_sim[maximum_idx]).round(8).tolist(), 'cross_buffer_maximum_cover_m': round(float(road_sweep[max_row,max_col]), 2), 'cross_buffer_m': cross_radius, 'cross_buffer_peak_chainage_m': int(sample_chain[max_col]), 'cross_buffer_peak_left_offset_m': int(10*max_row-cross_radius), 'profile_100m': [{'chainage_m': int(sample_chain[i]),'cover_m': round(float(road_H[i] - 960), 2)} for i in range(0,len(sample_chain),10)]},
        'highest_dem_cell': {'lon_lat_deg': peak_ll.round(8).tolist(), 'surface_m': round(peak_surface, 2), 'horizontal_separation_to_opera_m': round(float(np.linalg.norm(delta)), 1), 'summit_minus_opera_height_m': round(peak_gap, 1), 'straight_summit_to_opera_m': round(math.hypot(np.linalg.norm(delta), peak_gap), 1)},
        'nearest_1400_m_contour_for_opera_height': sample(lonlat(*(op_pos+candidate)), op_H) | {'e_n_offset_m': candidate.tolist(), 'horizontal_separation_m': round(float(distance_to_band.min()), 1), 'selection': 'nearest 10 m lattice point within +/- 5 m of target cover in a 1 km box'},
    }
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
