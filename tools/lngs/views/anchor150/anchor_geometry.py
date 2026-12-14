"""Replay local detector control geometry. The calculation reads no radar image."""
import argparse
import json
import math
from io import BytesIO
from itertools import combinations
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
OPERA = np.array([4582167.465, 1106521.805, 4283602.714])
BOREXINO = np.array([4582157.919, 1106469.341, 4283636.931])
CERN_ETRF = np.array([4394369.327, 467747.795, 4584236.112])
CERN_ITRF = np.array([4394368.952, 467748.181, 4584236.410])
GIGS_LL = (13.572833, 42.453167)
GIGS_HEIGHT_ASL = 960
SEMI_MAJOR = 6378137.0
E2 = .00669438002290
LOCAL_EGM96_SEPARATION = 47.458
DEM_URL = ('https://tinitaly.pi.ingv.it/TINItaly_1_1/wcs?service=WCS&version=2.0.1&request=GetCoverage'
    '&coverageId=TINItaly_1_1__tinitaly_dem&format=image%2Ftiff&subset=E%28875950%2C876500%29&subset=N%284710050%2C4710480%29')
UTM32_E_N_M = {'opera':(876315.633,4710304.329),'borexino':(876264.738,4710341.507),'gigs':(876048.152,4710233.273)}

# Manual readings of three paper figures. These places are detector points only.
HALL_TOPVIEW_2008 = {'detector_borexino': (423,573), 'opera_upstream_magnet': (795,554),
    'underground_hall_long_axis_px': (309,933), 'underground_hall_side_axis_px': (508,631),
    'stainless_steel_sphere_diameter_px': 94, 'stainless_steel_sphere_diameter_m': 13.7}
MODERN_PLAN_2025 = {'gingerino_gigs_dot': (503,188), 'north_south_ends_hall_c_y': (273,438),
    'left_right_walls_hall_c_x': (707,737), 'scale_bar_0_100m_x': (843,986),
    'drawing_dimensions_px': (1132,1600)}
COSMIC_2012 = {'interferometer_corner_near_gigs_xy': (502,220),
    'hall_c_north_south_end_y': (337,527), 'hall_c_walls_x': (728,767),
    'lvd_and_opera_eastern_edges_x': (501,762), 'published_lvd_opera_eastern_sides_m': (160,2)}
HOLLNAGEL_2018 = {'scale_bar_0_100m_x':(782,885),'cngs_reference_dot':(612,1299),'opera_indicated_axis':(704,1313),
    'reference_local_X_Y_m_in_caption':(-86,2.6),'old_cern_cngs_hall_B_range_m':730520.3,'figure_north_arrow_tail_tip_xy':((829,1287),(871,1244))}


def bearing(v):
    return math.degrees(math.atan2(v[0],v[1])) % 360


def llh(xyz):
    x,y,z=xyz
    radial=math.hypot(x,y)
    lat=math.atan2(z,radial*(1-E2))
    for _ in range(9):
        curvature=SEMI_MAJOR/math.sqrt(1-E2*math.sin(lat)**2)
        lat=math.atan2(z+E2*curvature*math.sin(lat),radial)
    return math.degrees(math.atan2(y,x)),math.degrees(lat),radial/math.cos(lat)-curvature


def xyz(lon,lat,height):
    lon,lat=map(math.radians,(lon,lat))
    curvature=SEMI_MAJOR/math.sqrt(1-E2*math.sin(lat)**2)
    return np.array([(curvature+height)*math.cos(lat)*math.cos(lon),
        (curvature+height)*math.cos(lat)*math.sin(lon),(curvature*(1-E2)+height)*math.sin(lat)])


def enu_matrix(lon,lat):
    lon,lat=map(math.radians,(lon,lat))
    return np.array([[-math.sin(lon),math.cos(lon),0],
        [-math.sin(lat)*math.cos(lon),-math.sin(lat)*math.sin(lon),math.cos(lat)],
        [math.cos(lat)*math.cos(lon),math.cos(lat)*math.sin(lon),math.sin(lat)]])


def rod(azimuth):
    azimuth=math.radians(azimuth)
    return np.array([math.sin(azimuth),math.cos(azimuth)])


def rounding(x,digits=3):
    return np.round(x,digits).tolist()


def plan_points(holders, cross_sign=1, hall=HALL_TOPVIEW_2008):
    north,south=holders['north_south_ends_hall_c_y']
    left,right=holders['left_right_walls_hall_c_x']
    xmin,xmax=hall['underground_hall_long_axis_px']
    ymin,ymax=hall['underground_hall_side_axis_px']
    result={}
    for key in ('detector_borexino','opera_upstream_magnet'):
        x,y=hall[key]
        x_fraction=(x-xmin)/(xmax-xmin)
        y_fraction=(y-(ymin+ymax)/2)/(ymax-ymin)
        result[key]=np.array([(left+right)/2-cross_sign*y_fraction*(right-left),north+x_fraction*(south-north)])
    return np.array([result['opera_upstream_magnet'], result['detector_borexino'],holders['gingerino_gigs_dot']],dtype=float)


def pair_registration(pixels,es,indices):
    # Imaginary direction reverses the image's down coordinate.
    p=pixels[:,0]-1j*pixels[:,1]
    world=es[:,0]+1j*es[:,1]
    a,b=indices
    multiplier=(world[b]-world[a])/(p[b]-p[a])
    predicted=world[a]+multiplier*(p-p[a])
    return np.c_[predicted.real,predicted.imag],abs(multiplier),bearing([multiplier.real,multiplier.imag])


def fixed_registration(pixels,es,indices,scale,x_bearing):
    # In an unreflected map, pixel y-down is x-right rotated clockwise by 90 degrees.
    position=scale*pixels@np.stack((rod(x_bearing),rod(x_bearing+90)))
    predicted=position+np.mean((es-position)[list(indices)],axis=0)
    return predicted,scale,x_bearing


def registration_sensitivity(es, x_bearing, scale):
    rng=np.random.default_rng(150)
    combinations_=list(combinations(range(3),2))
    rows=[[] for _ in combinations_]
    for _ in range(600):
        modern=MODERN_PLAN_2025.copy()
        hall=HALL_TOPVIEW_2008.copy()
        for name,spread in [('gingerino_gigs_dot',7),('north_south_ends_hall_c_y',10),('left_right_walls_hall_c_x',4)]:
            modern[name]=np.array(modern[name])+rng.uniform(-spread,spread,2)
        for name,spread in [('detector_borexino',4),('opera_upstream_magnet',14),('underground_hall_long_axis_px',5)]:
            hall[name]=np.array(hall[name])+rng.uniform(-spread,spread,2)
        pixels=plan_points(modern,cross_sign=rng.choice([-1,1]),hall=hall)
        for k,indices in enumerate(combinations_):
            test=(set(range(3))-set(indices)).pop()
            flexible=pair_registration(pixels,es,indices)
            fixed=fixed_registration(pixels,es,indices,scale,x_bearing)
            pair_error=np.linalg.norm(flexible[0][test]-es[test])
            fixed_error=np.linalg.norm(fixed[0][test]-es[test])
            rows[k].append([pair_error,fixed_error,flexible[1],flexible[2]])
    return {'order':['OPERA+Borexino','OPERA+GIGS','Borexino+GIGS'],
        'columns':['free_scale_holdout_error_m','fixed_scale_holdout_error_m','free_scale_m_per_px','x_right_azimuth_deg'],
        'quantiles':[.05,.5,.95], 'rows':rounding(np.quantile(rows,[.05,.5,.95],axis=1).transpose(1,0,2),2),
        'method':'600 deterministic uniform pixel perturbations. Modern GIGS dot +/-7 px, Hall C ends +/-10 px and walls +/-4 px. Borexino drawing center +/-4 px, OPERA magnet +/-14 px, Hall C ends +/-5 px. Vary the sign of transverse registration. Sensitivity calculation, not a confidence interval.'}


def surface_checks(points, path):
    if path:
        content=Path(path).read_bytes()
    else:
        with urlopen(DEM_URL,timeout=10) as req:
            content=req.read(120001)
    if len(content)>120000:
        raise ValueError('Expected a tiny TINITALY subset')
    with Image.open(BytesIO(content)) as tif:
        dx,_,_,west,_,dy,_,north,*_=tif.tag_v2[34264]
        grid=np.array(tif)

    def interpolate(e,n):
        col,row=(e-west)/dx-.5,(n-north)/dy-.5
        i,j=math.floor(row),math.floor(col)
        vertical,horizontal=row-i,col-j
        west_edge=(1-vertical)*grid[i,j]+vertical*grid[i+1,j]
        east_edge=(1-vertical)*grid[i,j+1]+vertical*grid[i+1,j+1]
        return float(west_edge+horizontal*(east_edge-west_edge))

    results={}
    for label,(e,n) in UTM32_E_N_M.items():
        height=llh(points[label])[2]-LOCAL_EGM96_SEPARATION
        local=interpolate(e,n)
        values=[interpolate(e+ox,n+oy)-height for ox in range(-30,31,5) for oy in range(-30,31,5) if ox**2+oy**2<=900]
        results[label]={'UTM32_E_N_m':(e,n),'detector_or_sensor_height_ASL_m':round(height,2),
            'surface_ASL_m':round(local,2),'vertical_ground_to_point_m':round(local-height,2),
            'vertical_range_within_30m_of_control_m':rounding([min(values),max(values)],2)}
    return {'tiny_public_WCS_endpoint':DEM_URL,'values':results,
            'vertical_datum_note':'Detector heights use a common nearby EGM96 separation. TINITALY ground uses the Italian national reference. Allow vertical-datum uncertainty and several metres of terrain error on steep ground.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--terrain',type=Path,help='Optional existing copy of the small public TINITALY WCS response')
    args=parser.parse_args()
    opera_llh=llh(OPERA)
    transform=enu_matrix(*opera_llh[:2])
    gigs=xyz(*GIGS_LL,GIGS_HEIGHT_ASL+LOCAL_EGM96_SEPARATION)
    points={'opera':OPERA,'borexino':BOREXINO,'gigs':gigs}
    enu=np.array([transform@(p-OPERA) for p in points.values()]); es=enu[:,:2]
    cern_az=bearing((transform@(CERN_ETRF-OPERA))[:2]); figure_road_az=(cern_az+90)%360
    central_a24_station_ll=[(13+34/60+18.5/3600,42+26/60+47.2/3600),(13+34/60+55.5/3600,42+27/60+21.8/3600)]
    source_azimuth=bearing((transform@(xyz(*central_a24_station_ll[1],960)-xyz(*central_a24_station_ll[0],960)))[:2])
    modern_scale=100/np.diff(MODERN_PLAN_2025['scale_bar_0_100m_x'])[0]
    pixels=plan_points(MODERN_PLAN_2025)
    pixels_reflect=plan_points(MODERN_PLAN_2025,-1)
    labels=list(points)
    results={}
    for reference_pixels,pick in [(pixels,'preferred_transverse_pick'),(pixels_reflect,'alternative_transverse_pick')]:
        fits={}
        for indices in combinations(range(3),2):
            holdout=(set(range(3))-set(indices)).pop()
            name=f'{labels[indices[0]]}_plus_{labels[indices[1]]}'
            p,scale,direction=pair_registration(reference_pixels,es,indices)
            p_fixed,_,_=fixed_registration(reference_pixels,es,indices,modern_scale,figure_road_az)
            residual=p[holdout]-es[holdout]
            fixed=p_fixed-es
            fits[name]={'holdout_name':labels[holdout], 'map_scale_m_per_px':round(scale,4),
                'top_of_map_azimuth_deg':round((direction-90)%360,2), 'right_of_map_azimuth_deg':round(direction,2),
                'fitted_predictions_EN_m':rounding(p,2),'held_out_prediction_minus_control_EN_m':rounding(residual,2),
                'held_out_horizontal_error_m':round(float(np.linalg.norm(residual)),2),
                'fixed_metric_scale_road_oriented_predictions_EN_m':rounding(p_fixed,2),
                'fixed_metric_scale_errors_each_EN_m':rounding(fixed,2),'fixed_metric_scale_held_out_error_m':round(float(np.linalg.norm(fixed[holdout])),2)}
        results[pick]=fits
    pair_xyz={}
    altitudes=[]
    for i,j in combinations(range(3),2):
        p=enu[j]-enu[i]
        distance=np.linalg.norm(p[:2])
        others=(set(range(3))-{i,j}).pop()
        edge=es[j]-es[i]
        arm=es[others]-es[i]
        altitudes.append(abs(edge[0]*arm[1]-edge[1]*arm[0])/distance)
        pair_xyz[f'{labels[i]}_to_{labels[j]}']={'east_north_up_m':rounding(p,2),'azimuth_clockwise_from_true_north_deg':round(bearing(p[:2]),2),
            'horizontal_m':round(float(distance),2),'straight_3d_m':round(float(np.linalg.norm(p)),2)}
    projections={}
    for name,azm in [('A24_true_approx',source_azimuth),('CNGS_line',cern_az%180),('east',90),('north',0)]:
        abscissa=enu[:,:2]@rod(azm); off=enu[:,:2]@rod(azm+90)
        projections[name]={'azimuth_deg':round(azm,3),'along_section_m':rounding(abscissa,2),
                          'across_section_m':rounding(off,2),'full_width_m':round(float(np.ptp(off)),2)}
    # Check against an independent published distance measured perpendicular to the two detectors' sides.
    cosmic_modern={'north_south_ends_hall_c_y':COSMIC_2012['hall_c_north_south_end_y'],
                   'left_right_walls_hall_c_x':COSMIC_2012['hall_c_walls_x'],
                   'gingerino_gigs_dot':COSMIC_2012['interferometer_corner_near_gigs_xy']}
    cosmic_pixels=plan_points(cosmic_modern)
    cosmic_scale=COSMIC_2012['published_lvd_opera_eastern_sides_m'][0]/np.diff(COSMIC_2012['lvd_and_opera_eastern_edges_x'])[0]
    cosmic_p_dists = np.linalg.norm(cosmic_pixels[np.array([0,0,1])]-cosmic_pixels[np.array([1,2,2])],axis=1)
    jphys=HALL_TOPVIEW_2008
    hallc_ranges={'published_nominal_length_m':100, 'published_nominal_height_m':18,
        'longitudinal_plan_separation_fraction':round((jphys['opera_upstream_magnet'][0]-jphys['detector_borexino'][0])/np.diff(jphys['underground_hall_long_axis_px'])[0],4),
        'borexino_sphere_calibration_separation_plan_m_approx':round(float(np.linalg.norm(np.array(jphys['opera_upstream_magnet'])-jphys['detector_borexino'])*jphys['stainless_steel_sphere_diameter_m']/jphys['stainless_steel_sphere_diameter_px']),2)}
    earth_input={'opera_ETRF2000_xyz_m':OPERA.tolist(),'borexino_IGS08_xyz_m':BOREXINO.tolist(),
        'gigs_lon_lat_deg':GIGS_LL,'gigs_reported_elevation_ASL_m':GIGS_HEIGHT_ASL,'common_geoid_offset_m_approx':LOCAL_EGM96_SEPARATION,
        'CERN_CNGS_target_ETRF2000_xyz_m':CERN_ETRF.tolist(),'CERN_target_ITRF2008_epoch_2012_3_xyz_m':CERN_ITRF.tolist(),
        'note':'For this tens-of-metres figure test approximate co-alignment of ETRF2000 and IGS08 is used. Source frame / epoch differences are included in the interpretation, not used for survey-grade coordinates.'}
    u=(BOREXINO-CERN_ITRF)/np.linalg.norm(BOREXINO-CERN_ITRF)
    range_only={'linearized_away_from_CERN_unit_ENU_at_LNGS':rounding(transform@u,6),
        'Borexino_range_m':730472.082,'LVD_line_IL10_range_m':730543.426,'ICARUS_mean_line10_top_floor_range_m':730488.225,
        'LVD_minus_Borexino_range_m':71.344,'ICARUS_minus_Borexino_range_m':16.143,
        'range_correction_bound_for_300m_transverse_offset_m':round(300**2/(2*730472),3),
        'meaning':'A single published range restricts mainly one projection. It cannot yield two plan coordinates or an altitude. The separate LVD upstream-wall convention is a different reference.'}
    historical_b=np.array(HOLLNAGEL_2018['cngs_reference_dot'])-HOLLNAGEL_2018['opera_indicated_axis']
    historical_b_scale=100/np.diff(HOLLNAGEL_2018['scale_bar_0_100m_x'])[0]
    out={'public_inputs':earth_input,'point_order':labels,
         'point_lon_lat_ellipsoid_h':{name:[round(lon,8),round(lat,8),round(height,3)] for name,p in points.items() for lon,lat,height in [llh(p)]},
         'point_approx_ASL_m':[round(llh(p)[2]-LOCAL_EGM96_SEPARATION,2) for p in points.values()],
         'point_ENU_relative_to_OPERA_m':rounding(enu,2),'pair_vectors':pair_xyz,
         'independent_surface_points':surface_checks(points,args.terrain),
         'CERN_distances_recomputed_from_matching_published_frames_m':{'opera_ETRF':round(float(np.linalg.norm(OPERA-CERN_ETRF)),4), 'borexino_IGS08_ITRF2008_2012_3':round(float(np.linalg.norm(BOREXINO-CERN_ITRF)),4)},
         'LVD_ICARUS_range_only_constraints':range_only,
         'long_section_test':{'minimum_full_horizontal_strip_width_for_all_three_m':round(min(altitudes),2),
             'horizontal_strip_width_for_baseline_parallel_strikes_m':rounding(altitudes,2),
             'section_projections':projections,'caveat':'Contains all control points in one single zero-thickness vertical plane only if this width is zero.'},
         'paper_figures_manual_picks':{'hall_c_detector_plan_JPhys_2008_p5_px_1273x1800':HALL_TOPVIEW_2008,'modern_floor_plan_ResearchSquare_p9_px_1132x1600':MODERN_PLAN_2025,'cosmic_muon_plan_arxiv_p13_px_1272x1800':COSMIC_2012},
         'bulk_map_checks':{'modern_printed_scale_bar_m_per_px':round(modern_scale,5),
             'modern_detected_point_picks_px':rounding(pixels,2),'modern_opposite_transverse_transfer_picks_px':rounding(pixels_reflect,2),
             'pair_holdout_registrations':results, 'modern_plan_EN_axis_x_right_azimuth_using_OPERA_note_Geneva_arrow_deg':round(figure_road_az,2),
             'adjacent_1993_A24_station_coordinates_lon_lat':central_a24_station_ll,
             'a24_center_bearing_from_adjacent_stations_true_deg':round(source_azimuth,3),
             'holdout_pixel_pick_sensitivity':registration_sensitivity(es,figure_road_az,modern_scale),
             'modern_figure_scale_bar_pair_plan_separations_m':rounding(np.linalg.norm(pixels[np.array([0,0,1])]-pixels[np.array([1,2,2])],axis=1)*modern_scale,2),
             'cosmic_plan_scale_from_LVD_OPERA_eastern_sides_m_per_px':round(cosmic_scale,5),
             'cosmic_2012_pair_plan_separations_m_using_GIGS_approx_corner':rounding(cosmic_p_dists*cosmic_scale,2),
             'hollnagel_fig_4_11':{'source_picks':HOLLNAGEL_2018,'read_off_reference_to_OPERA_total_distance_m':round(float(np.linalg.norm(historical_b)*historical_b_scale),2),
                  'read_off_horizontal_graphic_distance_m':round(float(abs(historical_b[0])*historical_b_scale),2),
                  'not_detector_at_CERN_range_label':'730520.3 m is the earlier Hall B CNGS reference. It is not OPERA, Borexino or the ICARUS detector.'},
             'hall_c_local_checks':hallc_ranges,
             'note':'Each pair fixes a separate planar similarity with the remaining point held out. The 2008 detector positions transfer to the modern plan by fractional locations in Hall C. These are pick hypotheses. No exact device point is drawn in the modern diagram except the GIGS dot.'},
         'sources':{'opera_note_tables_4_5':'https://www.earth-prints.org/server/api/core/bitstreams/b31d9060-b046-49bc-bb92-9ee215b879f4/content#page=7','opera_figure1':'https://www.earth-prints.org/server/api/core/bitstreams/b31d9060-b046-49bc-bb92-9ee215b879f4/content#page=3','opera_point_meaning':'https://cds.cern.ch/record/1384741/files/arXiv%3A1109.4897.pdf#page=12',
            'borexino_geodesy':'https://arxiv.org/pdf/1207.6860#page=3','lvd_geodesy':'https://arxiv.org/pdf/1208.1392#page=2','icarus_geodesy':'https://doi.org/10.1007/JHEP11(2012)049','horizontal_LVD_OPERA_distance':'https://arxiv.org/pdf/1206.2488#page=13',
            'hall_c_plan':'https://iopscience.iop.org/article/10.1088/1742-6596/116/1/012004/pdf#page=5',
            'modern_plan':'https://assets-eu.researchsquare.com/files/rs-7401493/v1_covered_c106c68f-9f5a-4c0b-acf8-b6aa6d19cb4f.pdf?c=1757340937#page=9',
            'gigs_fdsn':'https://webservices.ingv.it/fdsnws/station/1/query?net=IV&sta=GIGS&format=text&level=station',
            'asce_geodetic_ranges_and_target':'https://re.public.polimi.it/retrieve/e0c31c0a-8209-4599-e053-1705fe0aef77/Barzaghi_Betti_Biagi_Pinto_Visconti.pdf#page=8',
            'cngs_project_reference_point_separate':'https://fiona.uni-hamburg.de/07e72607/dissertation-opera-hollnagel.pdf#page=49',
            'older_range_survey_precision':'https://proceedings.jacow.org/IPAC2013/papers/wepme041.pdf#page=1',
            'independent_central_road_station_bearing':'https://doi.org/10.1023/A:1009786605055',
            'geoid':'https://cdn.proj.org/us_nga_egm96_15.tif','old_section':'https://www.geotech-fr.org/sites/default/files/rfg/article/12-1.pdf#page=18',
            'current_lab_nominal_dimensions':'https://www.lngs.infn.it/en/lngs-overview/'}}
    (HERE/'evidence.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main()
