"""Digitize the two marked LNGS views and register the clean zoom texture."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
JRE = {
    'video_id': 'bhaz6vd4nSI', 'clean_s': 7458, 'full_s': 7468, 'zoom_s': 7492,
    'clean_box': [182,62,1036,494], 'full_box': [182,106,1036,539], 'zoom_box': [118,132,744,472],
    'x_ticks_clean_px': [293,404,515,627,738,850,961],
    'y_ticks_clean_px': [134,206,278,350,422,494],
    'x_ticks_marked_px': [293,404,515,627,738,850,961],
    'y_ticks_marked_px': [179,251,323,396,468,539],
    'full_oval_xyxy_px': [443,305,623,416], 'zoom_oval_xyxy_px': [440,185,629,332],
    'zoom_leader_ends_px': [[627,252],[768,285]], 'pointer_xy_px': [422,375],
    'road_leader_endpoints_px': [[357,285],[614,450]],
    'zoom_witness_xy_px': {'left_hotspot': [378,375], 'right_hotspot': [489,400], 'bright_vertical_stripe_crossing': [276,286], 'bright_right_column_knot': [695,333]},
    'clean_full_visual_details_px': {'top_of_plot_over_zoom_oval': [555,62], 'upper_bright_band_over_zoom_oval': [555,180], 'left_broad_crest': [453,117], 'right_broad_crest': [886,65]},
}
SPOLETO = {
    'video_id': 'JUdocRQ7NyQ', 'clean_s': 2747, 'full_s': 2755, 'clean_zoom_s': 2770, 'zoom_s': 2782,
    'clean_box': [262,187,928,524], 'full_box': [262,187,928,524], 'zoom_box': [173,187,701,455],
    'x_ticks_clean_px': [349,435,522,609,695,782,869],
    'y_ticks_clean_px': [243,299,356,412,469,524],
    'x_ticks_marked_px': [349,435,522,609,695,782,869],
    'y_ticks_marked_px': [243,299,356,412,469,524],
    'full_oval_xyxy_px': [465,341,606,428], 'zoom_oval_xyxy_px': [463,228,611,343],
    'road_leader_endpoints_px': [[398,326],[598,453]],
    'zoom_witness_xy_px': {'left_hotspot': [414,376], 'right_hotspot': [501,397], 'bright_vertical_stripe_crossing': [339,309], 'bright_right_column_knot': [657,344]},
    'clean_full_visual_details_px': {'top_of_plot_over_zoom_oval': [554,187], 'upper_bright_band_over_zoom_oval': [554,273], 'left_broad_crest': [473,233], 'right_broad_crest': [809,188]},
}
WEBSITE_BASE = 'https://www.harmonicsar.com/HarmonicSAR/Gran_Sasso/'


def load_jre(video, seconds):
    path = HERE / f'work-slide-input-{seconds}.png'
    try:
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-threads', '1', '-ss', str(seconds), '-i', str(video),
                        '-frames:v', '1', '-vf', 'crop=575:286:675:407,scale=1150:572', str(path)], check=True)
        with Image.open(path) as frame:
            return np.asarray(frame.convert('RGB'), dtype=float)
    finally:
        path.unlink(missing_ok=True)


def load_spoleto(folder, seconds):
    with Image.open(folder / f'{seconds:06d}.jpg') as frame:
        frame.thumbnail((1150,650))
        return np.asarray(frame.convert('RGB'), dtype=float)


def clean_feature(blue):
    # Remove broad illumination and downweight the nearly vertical streaks.
    return gaussian_filter(blue, (1, 1)) - gaussian_filter(blue, (7, 2.2))


def crop(image, box):
    x0,y0,x1,y1 = box
    return image[y0:y1:2, x0:x1:2]


def midpoint(box):
    x0,y0,x1,y1 = box
    return np.array([(x0+x1)/2, (y0+y1)/2])


def register(reference, detail, cfg):
    reference = clean_feature(crop(reference, cfg['clean_box'])[:,:,2])
    zoom_panel = crop(detail, cfg['zoom_box'])
    y,x = np.indices(zoom_panel.shape[:2])
    x = 2*x + cfg['zoom_box'][0]
    y = 2*y + cfg['zoom_box'][1]
    mask = np.ones_like(x, dtype=bool)
    if 'zoom_leader_ends_px' in cfg:
        cx,cy = midpoint(cfg['zoom_oval_xyxy_px'])
        rx,ry = (np.array(cfg['zoom_oval_xyxy_px'][2:]) - cfg['zoom_oval_xyxy_px'][:2]) / 2
        radius = ((x-cx)/rx)**2 + ((y-cy)/ry)**2
        (lx0,ly0),(lx1,ly1) = cfg['zoom_leader_ends_px']
        px,py = cfg['pointer_xy_px']
        mask &= np.abs(radius-1) >= .30
        mask &= (x < lx0-12) | (np.abs(y-(ly0+(ly1-ly0)/(lx1-lx0)*(x-lx0))) >= 13)
        mask &= (x-px)**2+(y-py)**2 >= 13**2
        mask &= zoom_panel[:,:,0] < zoom_panel[:,:,2]+8
    blue = zoom_panel[:,:,2].copy()
    blue[~mask] = np.percentile(blue[mask],35)
    texture = clean_feature(blue)
    x0,y0,x1,y1 = cfg['zoom_box']
    xs,ys = (x0+x1)/2,(y0+y1)/2
    regions = {'all': mask, 'left': mask & (x<xs), 'right': mask & (x>=xs), 'top':mask & (y<ys), 'bottom':mask & (y>=ys)}

    def score(sx, sy, region, mirror):
        weight = zoom(region.astype(float), (sy,sx), order=1)
        template = zoom(texture, (sy,sx), order=1)
        if mirror:
            weight,template = np.fliplr(weight),np.fliplr(template)
        total = weight.sum()
        centered = template-(template*weight).sum()/total
        weight,centered = weight[::-1,::-1],centered[::-1,::-1]
        cov = fftconvolve(reference,weight*centered,mode='valid')
        mean = fftconvolve(reference,weight,mode='valid')
        var = fftconvolve(reference**2,weight,mode='valid')-mean**2/total
        tpl_var = (weight*centered**2).sum()
        correlation = cov/np.sqrt(np.maximum(var*tpl_var,1e-9))
        row,col = np.unravel_index(int(correlation.argmax()),correlation.shape)
        return float(correlation[row,col]),float(sx),float(sy),int(col),int(row)

    def optimize(sxs,sys,region,mirror):
        return max(score(sx,sy,region,mirror) for sx in sxs for sy in sys)

    results = {}
    coarse = np.arange(.15,.751,.025)
    for name, region in regions.items():
        # Fit all pixels and the mirror over the whole search box. Verify subregions separately.
        for mirror in ([False,True] if name == 'all' else [False]):
            if name == 'all':
                _,sx,sy,_,_ = optimize(coarse,coarse,region,mirror)
                fine_radius = .045
            else:
                _,sx,sy,_,_ = results['all']
                fine_radius = .035
            fine = np.arange(-fine_radius,fine_radius + .002,.005)
            results['horizontal_mirror' if mirror else name] = optimize(sx+fine,sy+fine,region,mirror)
    return results


def solve(cfg, clean, zoom_frame):
    registrations = register(clean, zoom_frame, cfg)
    specs = {}
    for version in ('clean','marked'):
        fit_x = np.polyfit(cfg[f'x_ticks_{version}_px'], np.arange(1000,7001,1000), 1)
        fit_y = np.polyfit(cfg[f'y_ticks_{version}_px'], np.arange(500,3001,500), 1)
        specs[version] = [fit_x,fit_y]

    def coordinate(point, version):
        return [round(float(np.polyval(c,p)),1) for c,p in zip(specs[version],point)]

    def marked_box(box):
        return {'min_max_units': [coordinate(box[:2],'marked'),coordinate(box[2:],'marked')],
                'center_units': coordinate(midpoint(box),'marked')}

    def register_point(point, solution):
        _,sx,sy,i,j = solution
        xp,yp = np.array(point)-cfg['zoom_box'][:2]
        # ndimage.zoom uses both endpoints as pixel centers.
        x0,y0,x1,y1 = cfg['zoom_box']
        width,height = len(range(x0,x1,2)),len(range(y0,y1,2))
        sx_effective = (round(width*sx)-1)/(width-1)
        sy_effective = (round(height*sy)-1)/(height-1)
        return coordinate([cfg['clean_box'][0]+2*i+sx_effective*xp,cfg['clean_box'][1]+2*j+sy_effective*yp],'clean')

    boxes = {}
    for name,solution in registrations.items():
        if name == 'horizontal_mirror':
            continue
        box = cfg['zoom_oval_xyxy_px']
        boxes[name] = {'min_max_units': [register_point(box[:2],solution),register_point(box[2:],solution)],
                       'center_units': register_point(midpoint(box),solution)}
    zoom_solution = registrations['all']
    return {
        'source_and_digitization': cfg,
        'axes_affine_fits_slope_intercept': {key: [coeff.tolist() for coeff in value] for key,value in specs.items()},
        'full_plot_bounds_units': [coordinate(cfg['clean_box'][:2],'clean'),coordinate(cfg['clean_box'][2:],'clean')],
        'full_oval': marked_box(cfg['full_oval_xyxy_px']),
        'road_leader_endpoints_units': [coordinate(point,'marked') for point in cfg['road_leader_endpoints_px']],
        'registration_order': ['masked_correlation','nominal_scale_x','nominal_scale_y','translation_x_half_px_in_clean_plot','translation_y_half_px_in_clean_plot'],
        'registration': registrations, 'transferred_zoom_oval': boxes,
        'transferred_zoom_plot_bounds_units': [register_point(cfg['zoom_box'][:2],zoom_solution),register_point(cfg['zoom_box'][2:],zoom_solution)],
        'transferred_visual_witness_units': {name:register_point(point,zoom_solution) for name,point in cfg['zoom_witness_xy_px'].items()},
        'clean_full_visual_details_units': {name:coordinate(point,'clean') for name,point in cfg['clean_full_visual_details_px'].items()},
    }


def website_checks():
    # Display pixel picks in the 840 px wide thumbnail of the source PNG.
    x_ticks = [120,213,306,399,491,584,677,769]
    y_ticks = [54,92,131,170,209,247,286,325,363,402]
    fit_x = np.polyfit(x_ticks,np.arange(1000,8001,1000),1)
    fit_y = np.polyfit(y_ticks,np.arange(500,5001,500),1)

    def xy_in_units(xy):
        return [round(float(np.polyval(fit_x,xy[0])),1),round(float(np.polyval(fit_y,xy[1])),1)]

    ellipse = [376,181,511,303]
    files = {
        'Laboratorio_Gran_Sasso_5a.png': {'x_ticks_px':x_ticks,'y_ticks_px':y_ticks,'laboratory_oval_px':ellipse,
            'laboratory_oval_bounds_units':[xy_in_units(ellipse[:2]),xy_in_units(ellipse[2:])],
            'laboratory_oval_center_units':xy_in_units(midpoint(ellipse)),
            'double_tunnel_leader_tip_units':xy_in_units([297,341]),
            'colorbar_range':[.1,.4],'display':'separate false-color panel with Laboratory and Double Tunnel arrows'},
        'Gran_Sasso_Azimuth_1.png': {'x_tick_range':[2000,16000],'y_tick_range':[100,600],
            'colorbar_range':[.1,.5],'display':'no facility marker'},
        'Gran_Sasso_ICIEYE_5.png': {'x_tick_range':[3000,5500],'y_tick_range':[500,850],
            'colorbar_range':[.1,.3],'display':'artist plan overlay; no depth datum'},
        'Gran_Sasso_ICIEYE_6.png': {'display':'close crop with picture overlay; no numeric axes in the published PNG'},
        'Gran_Sasso_ICIEYE_3.png': {'x_tick_range':[2000,16000],'y_tick_range':[100,1100],
            'colorbar_range':[.1,.5],'display':'horizontal flip, including tick labels'},
    }
    return {name:{'url':WEBSITE_BASE+name, **details} for name,details in files.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jre-video', required=True, type=Path, help='Local 1280 x 720 copy')
    parser.add_argument('--spoleto-frames', required=True, type=Path, help='Local 1920 x 1080 frames named by zero-padded video seconds')
    parser.add_argument('--output', type=Path, default=HERE/'slides.json')
    args = parser.parse_args()
    jre = solve(JRE,load_jre(args.jre_video,JRE['clean_s']),load_jre(args.jre_video,JRE['zoom_s']))
    spoleto=solve(SPOLETO,load_spoleto(args.spoleto_frames,SPOLETO['clean_s']),load_spoleto(args.spoleto_frames,SPOLETO['clean_zoom_s']))
    report = {'unit':'Unlabelled display increment; axis units and spatial registration are missing',
              'source_jre':jre, 'source_spoleto':spoleto, 'different_website_displays':website_checks()}
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
