"""Register the painted bands of Naples page 46 to measured shaft openings.

Use Python 3.11+ with NumPy, SciPy and PyMuPDF as for zed_modes.py.
Inputs are the slide PDF, the three independent surveys cited below and
the recovered section geometry from zed_modes.json. No crops are saved.
"""
# the inlet widths run along the long walls. Their height cannot be used as the longitudinal coordinate.
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
import napoli_sources as src

HERE=Path(__file__).resolve().parent
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7682574614'
REFS={
    "Torre":"https://www.youtube.com/watch?v=21I0oAjEIdk&t=4499s",
    "Naples":"https://corradomalangaexperience.com/wp-content/uploads/Napoli_2023_pyramidion.pdf#page=46",
    "display_model":"https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7682031893",
    "inlets":"https://isida-project.org/upuaut-project/thefindings/thefindings.html#measures",
    "observed_lengths":"https://pdfs.petrieproject.com/cu31924012038927.pdf#page=118",
    "restored_lengths":"https://pdfs.petrieproject.com/cu31924012038927.pdf#page=119",
    "Smyth":"https://watchtowerdocuments.org/wp-content/documents/1867_Life_and_Work_at_the_Great_Pyramid_02_Smyth_bw.pdf",
    "Maragioglio_Rinaldi":"https://www.cheopspyramide.de/inhalt/dokumente/extern/maragioglio_piramidi_4tav.pdf#page=9",
    "room_equation":"https://symphony.arch.rpi.edu/~xiangn/Teach/AAAessentialMethodsModes.pdf#page=9"
}
LENGTHS={"N":412.59*.0254,"S":412.53*.0254}
BASE={"N":412.78*.0254,"S":412.53*.0254}
# Additional Measurements gives east side to east side, plus clear width. Smyth gives two ends in inches.
READINGS=[
    ("N","Upuaut",2.48,2.48+.21),
    ("S","Upuaut",2.49,2.49+.18),
    ("N","Smyth",98.3*.0254,106.6*.0254),
    ("S","Smyth breach",91.4*.0254,108.9*.0254),
    ("S","Smyth first course",93*.0254,104*.0254),
]

def bounds(lo,hi,wall_length):
    def p(x):
        return abs(math.cos(2*math.pi*x/wall_length))
    u=(lo+hi)/2
    x4=wall_length/4
    assert 0<lo<hi<wall_length/2
    phi=4*math.pi/wall_length
    mean_sq=.5+.5*(math.sin(hi*phi)-math.sin(lo*phi))/((hi-lo)*phi)
    peak=max(p(lo),p(hi))
    definition={"central_half":.25, "amplitude_ge_90pct":math.acos(.90)/(2*math.pi),
                "square_ge_half":.125, "central_peak":0.0}
    bands={}
    for tag,delta in definition.items():
        halfwidth=wall_length*delta
        limit=wall_length/2-halfwidth
        bands[tag]={"half_width_m":halfwidth,"center_meets":u>=limit,
                    "edge_meets":hi>=limit,"entire_width_meets":lo>=limit,
                    "fraction_walls":2*delta,
                    "fraction_allowable_centers":min(1.,2*halfwidth/(wall_length-hi+lo))}
    return dict(length_m=wall_length,east_edges_m=[lo,hi],center_east_m=u,
                center_west_m=wall_length-u,center_fraction=u/wall_length,
                center_to_midpoint_m=wall_length/2-u,
                nearest_edge_to_midpoint_m=wall_length/2-hi,
                center_to_node_signed_m=u-x4,contains_node=bool(lo<=x4<=hi),
                center_amplitude=p(u),center_square=p(u)**2,maximum_over_width=peak,
                mean_square_over_width=mean_sq,transverse_mode_at_both_walls=1.,
                bands=bands)


def alternatives(wall,reading,a,b):
    L=LENGTHS[wall]
    out=dict(nominal=bounds(a,b,L),base=bounds(a,b,BASE[wall]))
    if reading=="Upuaut":
        # Independent east/west pixel anchors from plate 8, fig. 2, at 82 dpi. Crop x=1299, y=1955, w=862, h=485.
        left,x0,x1,right={"N":(81,238,253,748),"S":(83,240,254,748)}[wall]
        out['plate8']=bounds((x0-left)*L/(right-left),(x1-left)*L/(right-left),L)
        out['expanded_three_cm']=bounds(a-.03,b+.03,L)
    # Test each reference drawing. Preserve either end or the same fraction.
    for tag,T in (('page46',10.),('page45',10.468)):
        out[tag+'_scaled']=bounds(a*T/L,b*T/L,T)
        out[tag+'_east']=bounds(a,b,T)
        out[tag+'_west']=bounds(T-L+a,T-L+b,T)
    return dict(wall=wall,source=reading,tests=out)


def data_checks(image,geom):
    # Read the published image directly in both orientations. The projected corners, not the dark stripe, set x.
    x,y,L,W,H=geom
    def read(coord,area,sx=0.,sy=0.):
        a,b=np.meshgrid(coord,np.linspace(.09,.91,101))
        if area=='floor':
            i=x+L*a-W*b
            j=y+L*a+W*b
        else:
            i=x+L*a
            j=y+L*a-H*b
        values=map_coordinates(image,[j+sy,i+sx],order=1)
        return np.nanmedian(np.where(values>35,(245-values)/190,np.nan),axis=0)
    ret={}
    for area in ('floor','wall'):
        pos=np.linspace(.15,.85,1401)
        profile=read(pos,area)
        nodes=[float(pos[j[np.argmin(profile[j])]]) for j in (np.flatnonzero(pos<.35),np.flatnonzero(pos>.65))]
        center=read(np.array([.5]),area)[0]
        tests=[]
        for side,method,a,b in READINGS[:2]:
            for orientation in ('east_first','west_first'):
                grid=np.linspace(a,b,31)/LENGTHS[side]
                if orientation=='west_first':
                    grid=1-grid
                med=read(grid,area)
                r=[float(read(grid[15:16],area,dx,dy)[0]) for dx in (-2.,0.,2.) for dy in (-2.,0.,2.)]
                tests.append(dict(wall=side,direction=orientation,center=float(med[15]),
                                  max_over_31_points=float(np.max(med)),center_range_with_2px_offset=[min(r),max(r)]))
        ret[area]=dict(nodes=nodes,picture_center=float(center),mouths=tests)
    return ret


def go(slides):
    modes=json.loads((HERE/'zed_modes.json').read_text())
    rgb,=src.arrays(slides,[286])
    assert hashlib.sha256(rgb.tobytes()).hexdigest()==modes['native_sha'][1]
    image=rgb.astype(float).mean(axis=-1)
    assert image.ndim==2
    pic=data_checks(image,modes['graph']['pressure']['geometry_xy_LWH'])
    rows=[alternatives(*reading) for reading in READINGS]
    for r in rows[:2]:
        assert r['tests']['nominal']['contains_node']
        assert not any(t['bands']['square_ge_half']['edge_meets'] for t in r['tests'].values())
    # Stress the last published decimals of both the clear width and east edge by half a unit each.
    stress={}
    for wall,source,a,b in READINGS[:2]:
        checks=[bounds(a+da,b+da+dw,LENGTHS[wall]+dl)
                for da in [-.005,.005] for dw in [-.005,.005] for dl in [-.00005,.00005]]
        stress[wall]=dict(max_center=max(x['center_amplitude'] for x in checks),
                          all_contain_node=all(x['contains_node'] for x in checks),
                          max_anywhere=max(x['maximum_over_width'] for x in checks))
    return dict(plan=PLAN,sources=REFS,frame_seconds=[4505,4510,4515],
                test='Distance x from east, length L. Normalized absolute amplitude |cos(2 pi x/L)|. A transverse first mode gives unit amplitude at either wall. Fractions are geometric coverage along each wall.',
                data='Upuaut table of chamber inlets. Wall lengths from Petrie mean readings. Plate 8 is the east-left convention. The 3 cm widening is a stress check, not a measurement error estimate. Smyth II pp. 110-111 gives separate limits for the wider damaged opening. These are alternative registrations, not independent pressure observations.',
                limits='Rigid sealed wall pattern before any duct coupling. A pressure node may have high particle velocity along the room. Pressure, energy density and net transmitted power need different tests. No instrument measured pressure in this calculation.',
                chart='Median darkness (245-gray)/190, read through height or width. Wire pixels below 36 ignored. Small negatives or saturation come from rasterization. Both surface readings are from one screen.',
                readings=rows,image=pic,last_place_stress=stress)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slides",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    results=go(args.slides)
    args.out.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    print([r['tests']['nominal']['center_amplitude'] for r in results['readings']])

