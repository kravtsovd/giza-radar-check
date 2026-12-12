"""Can the published Campbell rule keep a response confined to the historic aperture?

Inputs: campbell.py, SLC measurements, campbell/verifica.py geometry and
campbell/dopo_esito/diag_campbell.py use of signed maxima in the 12 Dec package
(guide.DIRECT). The historic measurements in Perring and Vyse, vol II appendix
pp. 131, 135, are 30 ft 6 in by 26 ft 3 in. See
https://watchtowerdocuments.org/wp-content/documents/1840_Operations_Carried_Out_at_the_Pyramids_of_Gizeh_vol_02_Howa.pdf#page=189
"""
# a binary opening puts a geometric bound on the response even with perfect displacement data.
from campbell import Path, argparse, np, json, zipfile, x, guide, write, focus
from scipy import ndimage

def aperture(az,east,north,orient=5.):
    angle=np.radians(az-90.-orient)
    chord=min(east/abs(np.cos(angle)),north/abs(np.sin(angle)))
    points=np.arange(-30,31)
    offsets=np.abs(points)<=chord/2
    inside=points[offsets]
    # Counts change only at the two edge crossings modulo one metre.
    faces=np.unique(np.r_[0.,1.,(-chord/2)%1,(chord/2)%1])
    spans=[]
    for lo,hi in zip(faces[:-1],faces[1:]):
        size=int((np.abs(points+(lo+hi)/2)<=chord/2).sum())
        spans.append(dict(start_m=lo,end_m=hi,samples=size))
    share=sum(u['end_m']-u['start_m'] for u in spans if u['samples']>=10)
    verify=ndimage.binary_opening(offsets,structure=np.ones(10,bool))
    assert abs(share-np.clip(chord-9,0,1))<1.e-10
    return dict(dimensions_m=[east,north],chord_m=chord,inside_m=inside,
                centered_surviving_p10=np.count_nonzero(verify),fraction_of_grid_phases_allowing_ten=share,
                grid_intervals=spans)

def consecutive(mask):
    a=np.r_[False,mask,False].astype(int)
    u,v=(np.flatnonzero(np.diff(a)==k) for k in (1,-1))
    return np.max(v-u,initial=0)

def signed_measure(root,layout,kind):
    prefix=root/f'line_0_{kind}'
    entry=json.loads(prefix.with_suffix('.json').read_text())
    x.check(prefix.with_suffix('.npz'),entry['trace_sha256'])
    with np.load(prefix.with_suffix('.npz'),allow_pickle=False) as d:
        y=focus.correct(dict(raw=d['raw'],spacing=np.array(layout['spacing'])))
        factor=2*np.pi*entry['delta_s']/d['scale']
    phi=np.multiply.outer(guide.DEPTH,np.arange(-850,851))
    signed=[]
    kept=[]
    for a,k in zip(y,factor):
        scores,ratio=focus.fits(a,phi*k,1300)
        signed.append(scores.max(axis=1))
        kept.append(np.max(scores,axis=1,where=ratio>.3,initial=0.))
    signed=np.stack(signed)
    kept=np.stack(kept)
    b=kept>0
    assert np.count_nonzero(b)==entry['b0.3']['cells']
    i,j=np.unravel_index(signed.argmax(),signed.shape)
    hist=(guide.DEPTH>=13.25)&(guide.DEPTH<=19.25)
    def ranges(a):return {k:a[t:t+11].sum() for k,t in [('center',25),('west',3),('east',47)]}
    def sweep(m):return max(consecutive(row) for row in m.T)
    r=ranges(signed)
    if kind=='G':
        assert np.allclose(list(r.values()),[.13,1.45,5.28],atol=.005)
        assert i==52 and guide.DEPTH[j]==3.25
    processed={}
    for p in [1,3,5,7,8,9,10,11]:
        gate=focus.support(kept,p)
        processed[p]=dict(total=np.count_nonzero(gate),points_in_center=np.count_nonzero(gate[25:36]),
            center_in_historical_band=np.count_nonzero(gate[25:36,hist]),sums=ranges(gate))
    return dict(signed=r,positive_only=ranges(np.maximum(0.,signed)),signed_max=signed[i,j],
                signed_max_point=i,signed_max_depth_m=guide.DEPTH[j],longest_run=sweep(b),
                longest_center_run=sweep(b[25:36]),longest_center_run_historical_band=sweep(b[25:36,hist]),gates=processed)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    a=p.parse_args()
    x.check(a.archive,guide.PACKAGE)
    with zipfile.ZipFile(a.archive) as z:
        g=json.loads(z.read('campbell/geometria.json'))
    layout=json.loads((a.work/'layout.json').read_text())
    az=layout['azimuth_deg']
    primary=aperture(az,9.30,8.)
    sensor=aperture(g['azimut_verso_sensore_gradi'],9.30,8.)
    assert abs(sensor['chord_m']-g['lunghezza_corda_m'])<1.e-7
    alt=aperture(az,30.5*.3048,26.25*.3048)
    out=dict(source=guide.DIRECT,scope='Post hoc. Uniform grid-phase fractions measure length within a one-metre interval. They are not empirical probabilities. A radar response need not stay within the opening. The phase estimate and the filter extent are different questions.',
             profile_azimuth_deg=az,sensor_azimuth_deg=g['azimut_verso_sensore_gradi'],sensor_geometry=sensor,published_geometry=primary,historical_geometry=alt,series={kind:signed_measure(a.work,layout,kind) for kind in ('A','G')})
    write(a.work/'support.json',out)
    for k,r in out['series'].items():
        print(k,r['signed'],r['longest_run'],r['longest_center_run_historical_band'])

if __name__=='__main__':main()


