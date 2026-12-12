"""Signed plan, controls and local tangent coordinates. Sources are in protocol.json."""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'osiris'))
from x50 import np, xyz, unit, geodetic, check, iceye
import slc_core as core

LOCK,FILE=(HERE/'protocol.sha256').read_text().split()
check(HERE/FILE,LOCK)
PLAN=json.loads((HERE/FILE).read_text())
P=PLAN['coordinates']
Q=PLAN['controls']
CORNERS=np.array(P['gpmp_nw_ne_se_sw'])-P['origin_gpmp']
ORIGIN=np.array([*P['origin_lat_lon'],0.])
LAT,LON=np.radians(ORIGIN[:2])
EAST=np.array([-np.sin(LON),np.cos(LON),0.])
UP=unit(xyz(ORIGIN+[0,0,1])-xyz(ORIGIN))
NORTH=np.cross(UP,EAST)
BASE=P['base_height_hae_m']
WAVELENGTHS=np.array([.24,.48,.0807481657])
DEPTH=648+8*np.arange(-16,17)
DATES=list(PLAN['slc'])
GAPS=(88.57,2.)
N=1701
W=1300

def encode(obj):
    if isinstance(obj,np.ndarray):return obj.tolist()
    if isinstance(obj,np.generic):return obj.item()
    raise TypeError(str(type(obj)))

def write(file,obj):
    tmp=file.with_suffix('.pending')
    tmp.write_text(json.dumps(obj,default=encode,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(file)

def controls():
    # Tangential shifts must be drawn on the unrotated drawing before either reflection.
    uv = np.array(P['unit_square_uv'])
    centered = 2*uv-1
    radius = abs(centered).max(1)
    normal = abs(centered).argmax(1)
    parallel=1-normal
    marks=np.arange(8)
    face=normal*2+(centered[marks,normal]>0)
    tangential=centered[marks,parallel]/radius
    count=Q['layout_count']
    delta=np.random.default_rng(Q['seed']).uniform(0,2,size=(count,4))[:,face]
    xy=np.tile(centered,(count+1,1,1))
    xy[1:,marks,parallel]=radius*((tangential+delta+1)%2-1)
    np.testing.assert_allclose(abs(xy).max(-1),np.broadcast_to(radius,xy.shape[:-1]))
    orient=np.array([[-1,-1],[-1,1]])[:,None,None,:]
    u,v=np.moveaxis(.5*(1+xy[None]*orient),-1,0)
    en=np.einsum('...j,jk->...k',np.stack(((1-u)*(1-v),u*(1-v),u*v,(1-u)*v),axis=-1),CORNERS)
    roof=P['model_height_m']*(1-radius)
    angles=2*np.pi*np.arange(32)/32
    refs=CORNERS.mean(0)+170*np.stack((np.cos(angles),np.sin(angles)),axis=1)
    return en,roof,refs

def tangent(en,h):
    loc=xyz(ORIGIN)+np.asarray(en)[:,0,None]*EAST+np.asarray(en)[:,1,None]*NORTH
    geo=geodetic(loc)
    geo[:,2]=h
    return geo

def sites():
    en,roof,refs=controls()
    target=en.reshape(-1,2)
    surface=tangent(target,BASE+np.tile(roof,len(target)//8))
    base=tangent(target,BASE)
    return np.vstack((surface,base,tangent(refs,BASE)))

@contextlib.contextmanager
def scene(root,date,verify=True):
    paths=PLAN['slc'][date]
    if verify:
        for obj in paths:check(root/obj['relative_path'],obj['sha256'])
    image=next(root/obj['relative_path'] for obj in paths if obj['relative_path'].endswith('.tif'))
    sc=iceye.Iceye(image.parent) if date=='20250602' else core.Scene(image)
    try:yield sc
    finally:sc.f.close()

def orbit(sc,locations):
    t0=sc.T*.5
    sat=core.orbit(sc,[t0])[0]
    v=core.orbit(sc,[t0+.05,t0-.05])
    v=(v[0]-v[1])/.1
    u=unit(xyz(locations+[0,0,1])-xyz(locations))
    los=sat-xyz(locations)
    d=np.linalg.norm(los,axis=1)
    look=unit(los)
    s=np.sqrt(1-np.sum(look*u,axis=1)**2)
    speed=np.linalg.norm(v-look*np.sum(v*look,axis=1)[:,None],axis=1)
    if isinstance(sc,iceye.Iceye):
        prf=float(sc.properties['iceye:processing_prf'])
        spacing=sc.spacing[::-1]
        dt=sc.T/sc.properties['iceye:processing_bandwidth_azimuth']
        bound=(dt,dt)
    else:
        g=sc.g
        spacing=np.array([g['col_sample_spacing'],g['row_sample_spacing']])
        projected=abs(sum(v*np.array(g['col_direction'])))
        prf=projected/spacing[0]
        rate=abs(np.polynomial.Polynomial(g['polar_angle_polynomial']['coefficients']).deriv()(t0))
        c=sc.collect['radar']['center_frequency']
        dt=1/(projected*(2*c/core.C)*rate)
        # A sensitivity range only. The unknown effective range weighting need not use either band edge.
        frac=sc.im['processed_range_bandwidth']/(2*c)
        bound=(dt/(1+frac),dt/(1-frac))
    k=d*s/(2*speed)
    return dict(prf=prf,dt=dt,dt_edges=bound,spacing=spacing,scale_per_m=k,slant=d,
                incidence=np.degrees(np.arcsin(s)),perp=speed,duration=sc.T)

def pixels(sc,points):
    p=sc.rpc(points)
    return p[:,::-1] if isinstance(sc,iceye.Iceye) else p

def geometry(sc):
    points=sites()
    native=pixels(sc,points)
    centers=np.rint(native).astype(int)
    if isinstance(sc,iceye.Iceye):
        limits=(sc.cols,sc.rows)
    else:limits=(sc.im['rows'],sc.im['columns'])
    assert (centers>=64).all() and (centers<=np.array(limits)-64).all()
    return dict(**orbit(sc,points),native=native,pts=centers,locations=points,limits=limits)

def details(sc,info):
    en,h,refs=controls()
    shape=en.shape
    pix=info['native'][:-32].reshape(2,*shape)
    d=pix[0,:,0]-pix[1,:,0]
    moves=[]
    for axis in np.eye(2):
        offsets=en[:,0].reshape(-1,2)
        shifts=[pixels(sc,tangent(offsets+a*axis,BASE)) for a in (.5,-.5)]
        moves.append((shifts[0]-shifts[1]).reshape(d.shape))
    jac=np.stack(moves,axis=-1)
    flat=np.linalg.solve(jac,d[...,None]).squeeze(-1)
    scale=info['scale_per_m'][:-32].reshape(2,*shape[:-1])[:,:,0]
    alias=scale[...,None]*WAVELENGTHS/info['dt']
    # This is one cycle in a rectangular W-sample observation, not a physical resolution claim.
    return dict(processing_Hz=info['prf'],metres_per_az_rg_pixel=info['spacing'],
            centre_seconds_per_Hz=info['dt'],band_edge_sensitivity=info['dt_edges'],dwell_s=sc.T,
            slant_range_m=np.percentile(info['slant'],[0,50,100]),
            incidence_deg=np.percentile(info['incidence'],[0,50,100]),
            perpendicular_speed_m_s=np.percentile(info['perp'],[0,50,100]),
            wavelength_m=WAVELENGTHS,period_m_by_lambda=alias.mean((0,1,2)),
            one_cycle_in_W_m=alias.mean((0,1,2))/W,roof_minus_base_px=d,
            ground_equivalent_east_north_m=flat,roof_minus_base_distance_m=np.linalg.norm(flat,axis=-1),
            fixed_pixels_az_rg=pix[:,:,0],control_reference_az_rg=info['native'][-32:],
            scale_per_lambda_m=scale,distinct_centers=len(np.unique(info['pts'],axis=0)),rows=len(info['pts']))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--work',required=True,type=Path)
    args=p.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    en,h,refs=controls()
    out=dict(protocol_sha256=LOCK,points_east_north_m=en[:,0],height_over_datum_m=h,
             positions_lat_lon_height=sites()[:-32].reshape(2,2,33,8,3)[:,:,0],
             coordinates='Roof, base. In each, the signed plan then the reflected alternative.',
             scenes={})
    for date in DATES:
        with scene(args.root,date,verify=False) as sc:
            info=geometry(sc)
            out['scenes'][date]=q=details(sc,info)
            print(date,info['limits'],info['pts'].min(0),info['pts'].max(0),q['distinct_centers'],
                  q['centre_seconds_per_Hz'],q['period_m_by_lambda'],q['one_cycle_in_W_m'])
    write(args.work/'geometry.json',out)

if __name__=='__main__':main()
