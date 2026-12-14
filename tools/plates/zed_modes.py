"""Which room and which pressure pattern are shown on slide 46?
Reproduce with Python 3.11+, NumPy, SciPy and PyMuPDF. The ordinary public
calculators are cited below. All numerical inputs are public. No images are exported.
"""
# frequency bins can combine distinct modes, so use the room edges and pressure pattern independently.
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
import napoli_sources as src

BOB='https://www.bobgolds.com/Mode/RoomModes.htm'
HUN='https://www.hunecke.de/en/calculators/room-eigenmodes.html'
JS='https://www.hunecke.de/js/raumeigenmoden-rechner.min.js'
FUND='https://symphony.arch.rpi.edu/~xiangn/Teach/AAAessentialMethodsModes.pdf#page=9'
PETRIE='https://pdfs.petrieproject.com/cu31924012038927.pdf#page='
CIRIE='https://corradomalangaexperience.com/wp-content/uploads/Cirie%CC%80-2023-low.pdf#page=13'
BASE=[5.234,10.468,4.877]
SPEED=1130/3.2808399
PAGE46=[10.,5.2,4.9]
SOURCES=[src.PDF+'#page=45',src.PDF+'#page=46',CIRIE,
         'https://www.youtube.com/watch?v=ZIot1T-RaA0&t=5487s',
         'https://www.youtube.com/watch?v=21I0oAjEIdk&t=4520s',
         BOB,HUN,JS,FUND]+[PETRIE+str(i) for i in (119,122,124,125,134)]
PLANS=['https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7681615418','https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7681798485']
# Transcribed from the graphic on p45, with blank percentage for the first row.
GOLD=[
[16.5,None,20.87,10.44,5.22,'010'],[32.9,49.8,10.47,5.23,2.62,'020'],[32.9,0,10.47,5.23,2.62,'100'],
[35.3,6.7,9.76,4.88,2.44,'001'],[36.8,4,9.36,4.68,2.34,'110'],[39.,5.6,8.83,4.42,2.21,'011'],
[46.5,16.1,7.41,3.70,1.85,'120'],[48.3,3.7,7.13,3.57,1.78,'021'],[48.3,0,7.13,3.57,1.78,'101'],
[49.4,2.2,6.97,3.49,1.74,'030'],[51,3.1,6.75,3.38,1.69,'111'],[58.4,12.6,5.9,2.95,1.47,'121'],
[59.3,1.5,5.81,2.9,1.45,'130'],[60.7,2.3,5.67,2.84,1.42,'031'],[65.8,7.7,5.23,2.62,1.31,'040'],
[65.8,0,5.23,2.62,1.31,'200'],[67.8,2.9,5.08,2.54,1.27,'210'],[69.,1.7,4.99,2.5,1.25,'131'],
[70.6,2.2,4.88,2.44,1.22,'002'],[72.5,2.6,4.75,2.38,1.19,'012'],[73.6,1.4,4.68,2.34,1.17,'140'],
[73.6,0,4.68,2.34,1.17,'220'],[74.7,1.4,4.61,2.31,1.15,'041'],[74.7,0,4.61,2.31,1.15,'201'],
[76.5,2.3,4.5,2.25,1.13,'211']]


def frequency(pqr,lengths,c=SPEED):
    return .5*c*math.sqrt(sum((i/x)**2 for i,x in zip(pqr,lengths)))


def page45():
    first=sorted((math.floor(10*frequency(q,BASE)+.5)/10,q) for q in itertools.product(range(7),repeat=3) if any(q))[:25]
    rows=[]
    for i,(f,q) in enumerate(first):
        diff=math.floor(10*(100-100*first[i-1][0]/f))/10 if i else None
        widths=[math.floor(344.424/f/n*100+.5)/100 for n in [1,2,4]]
        rows.append([f,diff,*widths,''.join(map(str,q))])
    sizes=[BASE,[5.234,10.468,5.924],[5.234,10.468,5.838],[5.239893,10.481437,5.838],[5.239893,10.481437,4.791]]
    axes=['010','020','100','001']
    return dict(code_sha256='9ea032cff5a15fafd07cfe2a05e6792275a9f865e956927e9f97377430ce0f63',
           lengths=BASE,speed_m_s=SPEED,fields=['Hz','percent_spacing','lambda_m','half','quarter','pqr'],observed=GOLD,recovered=rows,
           rows_complete=sum(a==b for a,b in zip(rows,GOLD)),
           cell_errors=[[i,j,x,y] for i,z in enumerate(zip(GOLD,rows)) for j,(x,y) in enumerate(zip(*z)) if x!=y],
           water=dict(slide_Cirie=[5.924,1.047,1.048],remainder_m=[5.924-1.047,5.924-1.048],
                      formula_height=math.pi**3/5.234-math.pi/3,level_for_4_877_at_entrance_m=5.838-4.877),
           axis_cases=[dict(m=L,Hz={key:frequency(list(map(int,key)),L) for key in axes}) for L in sizes],
           basis='Bob Golds uses 1130 ft/s, metric times 3.2808399. Sort frequencies rounded to tenths. Truncate percentage of current frequency since previous row. Wavelengths use 344.424 m/s and the rounded frequency. Both modes at 32.9 have vertical index zero.')


def model(lengths):
    # Reconstructed from the returned frequencies and bin assignments. No server-side code is assumed.
    L=np.asarray(lengths,dtype=float)
    v=np.indices([24,15,15]).reshape(3,-1).T[1:]
    f=np.linalg.norm(v/L,axis=1)*(343/2)
    bins=np.floor(12*np.log2(f/15.625)+.5).astype(int)
    occ=np.stack([np.isin(np.arange(53),bins[np.count_nonzero(v,axis=1)==n]) for n in [1,2,3]])
    b=42/L.sum()**(1/3)
    geom=2*np.floor(L*[1,1,1.414]*b/2+.5)
    return f,v,bins,occ,geom,b


def verify_today():
    # Both checks are against 2026-12-13 outputs of the public form. No network needed for the replay.
    rows=[]
    from urllib.parse import urlencode
    for args,eff,freq,ks,digest in [
       ([10.468,5.234,4.877],PAGE46,[17.2,33.,34.3,35.,37.2,39.,47.6,48.1,49.,51.1,51.4,59.1,61.1,62.2,66.,68.2,68.6,70.,70.4,72.1],
         [2,13,14,14,15,16,19,19,20,20,21,23,24,24,25,25,26,26,26,26],'7f0f933c350d3b1a3c64792c4b74dbcc9a99038c616f7757c291fedc3e7c1965'),
       ([10,5.2,5],[10.,5.2,5.],[17.2,33.,34.3,34.3,37.2,38.3,47.6,47.6,48.5,50.6,51.4,58.7,61.1,61.8,66.,68.2,68.6,68.6,70.1,70.7],
         [2,13,14,14,15,16,19,19,20,20,21,23,24,24,25,25,26,26,26,26],'6c7cd5be9f24722a7eea9387809a9ed7f50210c3f18a7ec7e5a2b452cc1d61ed')]:
        f,v,bins,occ,geom,b=model(eff)
        ix=np.argsort(f,kind='stable')[:20]
        sig=occ.astype(np.uint8).tobytes()
        assert hashlib.sha256(sig).hexdigest()==digest
        rows.append(dict(form=HUN,submitted=args,returned=eff,
                         result='https://www.cara.de/raumeigenmoden-rechner/calculate?'+urlencode(dict(usr='hunecke',spr='en',hos='https://www.hunecke.de',lx=args[0],ly=args[1],lz=args[2])),
                         first_20_Hz=freq,first_20_bins=ks,
                         matched_to_print_precision=int(np.count_nonzero(abs(f[ix]-freq)<=.05000001)),
                         half_rounding_Hz=[(round(float(x),8),y) for x,y in zip(f[ix],freq) if abs(abs(x-y)-.05)<1.e-8],
                         matched_assignments=int(np.count_nonzero(bins[ix]==ks)),
                         occupancy=[np.flatnonzero(m).tolist() for m in occ],
                         model_sha256=hashlib.sha256(sig).hexdigest()))
    return rows

def pressure_pattern(image):
    # Measure along the long vertical wall first. Predict an entirely different surface without changing gains.
    u,t=np.meshgrid(np.linspace(.035,.965,181),np.linspace(.08,.92,61))
    # Native px, x right, y down. Far floor corner and three edge vectors.
    geom=[551.5,1160.5,495,257,347]
    def norm(x):
        return float(np.sqrt(np.mean(x**2)))
    def read(box,area,shortcut=False):
        x,y,L,W,H=box
        if area=='wall':
            i=x+L*u
            j=y+L*u-H*t
            v=np.zeros_like(t)
            z=t
        else:
            i=x+L*u-W*t
            j=y+L*u+W*t
            v=t
            z=np.zeros_like(t)
        # Black wires can cross the floor. Take medians on each long-axis section for the power profile.
        a=map_coordinates(image,[j,i],order=1)
        obs=(245-a)/190
        use=a>35
        models=[('long_2',np.cos(2*np.pi*u)**2),('short_1',np.cos(np.pi*v)**2),
                ('up_1',np.cos(np.pi*z)**2),('long_1',np.cos(np.pi*u)**2),
                ('long_3',np.cos(3*np.pi*u)**2),('short_2',np.cos(2*np.pi*v)**2)]
        tests={}
        for name,h in models:
            b=h[use]
            k=obs[use]
            r=float(np.corrcoef(b,k)[0,1]) if np.std(b)>1.e-6 else None
            tests[name]=dict(r=r,rmse=norm(k-b))
        p=np.median(obs,axis=0)
        sm=np.cos(2*np.pi*u[0])**2
        nodes=[float(u[0,ix[np.argmin(p[ix])]]) for ix in np.split(np.arange(180),2)]
        return dict(tests=tests,used=int(use.sum()),sites=int(a.size),node_fractions=nodes,
                    profile_median_r=float(np.corrcoef(p,sm)[0,1]),
                    profile=([list(q) for q in zip(u[0,::6],p[::6])] if not shortcut else []))
    results={k:read(geom,k) for k in ['wall','floor']}
    limits=[]
    for s in itertools.product([-2,2],repeat=5):
        d=read(np.asarray(geom)+s,'floor',True)
        limits.append(d['tests']['long_2']['r'])
    return dict(geometry_xy_LWH=geom,
             definition='On wall and floor, use unit-normalized cos squared along each axis. Read darkness as (245-gray)/190 from the current drawing rule. Suppress wire edges below 36. No brightness fit.',
             walls=results,minimum_floor_r_at_2px=min(limits))


def read_screen(rgb):
    # Current grid, 12 equally spaced frequency slots per octave. The 53rd slot lies on the outside border.
    image=np.mean(rgb,axis=2)
    def runs(a):
        return np.flatnonzero(np.diff(np.r_[0,a,0])).reshape(-1,2)
    x=np.arange(147,668)
    ticks=[]
    for y in [139,146,153,160,167,174]:
        g=runs(image[y,x]<178)
        assert g.shape==(5,2)
        ticks.append(g.mean(axis=1)+x[0]-.5)
    tick=np.median(ticks,axis=0)
    rate,off=np.polyfit(12*np.arange(5),tick,1)
    px=rate*np.arange(52)+off
    def bars(delta=0):
        colors=[]
        for j,(a,b) in enumerate([(231,253),(288,320),(348,391)]):
            val=np.median(rgb[a:b,np.rint(px+delta).astype(int)],axis=0)
            target=np.array([[48,77,115],[66,107,158],[84,135,201]])[j]
            colors.append(np.linalg.norm(val-target,axis=1)<22)
        return np.array(colors)
    obs=bars()
    mask=rgb[194:213,260:367].astype(float)
    y,x=np.nonzero(mask[:,:,2]-mask[:,:,0]>31)
    marker=float((x.min()+x.max())/2+260)
    selected=(marker-off)/rate
    # The graph and the room use two copies of the same canvas width in the current calculator.
    unit=rate/3
    lengths=np.array([495.,257.,347.])
    measured=lengths/unit
    # Read the 1 m ruler endpoint centers on the diagonal x=y-1316, by projecting the two perpendicular marks.
    yy,xx=np.mgrid[1494:1571,180:263]
    dim=image[yy,xx]
    transverse=(dim<202)&(abs(yy-xx-1316)>3)
    k=.5*(xx+yy-1316)
    u1,u2=[np.median(k[transverse&(np.abs(k-t)<6)]) for t in [197.5,247.]]
    match=[]
    # Search the entire neighboring range of returned decimeter values, even beyond the public input cap.
    grid=(np.indices([21,21,21]).reshape(3,-1).T+[90,42,39])/10
    scales=42/np.cbrt(grid.sum(1))
    geom=2*np.floor(grid*np.array([1,1,1.414])*scales[:,None]/2+.5)
    errors=np.max(abs(geom*unit-lengths),axis=1)
    candidates=np.flatnonzero(errors<=7)
    for i in candidates:
        L=grid[i]
        f,v,ks,occ,edges,b=model(L)
        miss=np.where(occ[:,:52]!=obs)
        match.append(dict(lengths=L.tolist(),worst_edge_error_px=float(errors[i]),changed_bars=len(miss[0])))
    comparisons=[]
    for L in [PAGE46,[10.468,5.234,4.877],[10.,5.2,5.0],[10.468,5.234,5.924],[10.481437,5.239893,5.838]]:
        f,v,ks,occ,edges,b=model(L)
        err=occ[:,:52]!=obs
        differences=[np.flatnonzero(t).tolist() for t in err]
        total=int(np.sum(err))
        comparisons.append(dict(lengths=L,matched=156-total,changed=differences,edge_error_px=(edges*unit-lengths).tolist(),
                         ruler_error_px=float(b*unit-(u2-u1)),
                         modes_near_marker=[dict(xyz=q.tolist(),Hz=float(a)) for q,a in zip(v[ks==round(selected)],f[ks==round(selected)])]))
    return dict(calculator_js_sha256='6ff2f22f884ad9c66c605680c9b0582e9c35e3091a73ba42f8c373d6d20d57c4',
             form_checks=verify_today(),
             further_2026_12_13_returned_m=[[[10.4,5.2,4.9],[10.,5.2,4.9]],[[9.9,5.2,4.9],[9.9,5.2,4.9]],[[10.468,5.234,5.838],[10.,5.2,5.]]],graph_ticks_x=tick.tolist(),x_px_per_bin=rate,marker_x=marker,marker_bin=selected,
             slot_hz='15.625 * 2^(k/12). Read 52 inner slots per family. Slot 52 overlaps the outside frame. Peak frequencies before rounding select the closest slot in log frequency.',
             family_order=['axial','tangential','oblique'],occupied=[np.flatnonzero(y).tolist() for y in obs],
             different_read_2px=[int((bars(i)!=obs).sum()) for i in [-2,-1,1,2]],
             graph_px_per_canvas_unit=unit,edge_components_px=lengths.tolist(),edge_units=measured.tolist(),
             ruler_ends_projected_x=[float(u1),float(u2)],ruler_x_px=float(u2-u1),
             model='Current field dimensions returned in 0.1 m. Compare with a 343 m/s box. For shape, b=42/cbrt(sum of dimensions), side components round to nearest even integer after multiplication by b. Multiply height by 1.414 as well. The 1 m ruler has horizontal component b. Same pixel scale as the graph.',
             comparisons=comparisons,
             local_search=dict(bounds_m=[[9,11],[4.2,6.2],[3.9,5.9]],step=.1,number=len(grid),
                         filter='All three edge components within 7 native pixels. List every such possibility, including mismatched bars.',
                         survivors=match),pressure=pressure_pattern(image),
             caution='The historical calculator might have differed. A match identifies a displayed geometry under these rules, not the exact original keystrokes. Occupied slots are correlated and not repeated experiments.')

def box():
    # Petrie pp.80,85,86. Use the two end midpoints at the base and the measured width. Do not assume it was originally here.
    f=.0254
    room=np.r_[.5*(412.78+412.53),.5*(206.43+206.16)]*f
    base=np.array([48.35,50.06,53.32,56.54,67.62,68.06])*f
    ne_n,nw_n,nw_w,sw_w,sw_s,se_s=base
    width=38.50*f
    n=np.r_[nw_w+.5*width-room[0]/2,room[1]/2-.5*(ne_n+nw_n)]
    s=np.r_[sw_w+.5*width-room[0]/2,.5*(sw_s+se_s)-room[1]/2]
    center=.5*(s+n)
    v=(n-s)/2
    u=np.r_[v[1],-v[0]]*(width*.5/np.linalg.norm(v))
    return room,center,u,v


def bound(lengths,center,u,v):
    # Pressure P=A c + B d where c=cos(2 pi x/L), d=cos(pi y/W). Both signs for each factor are simultaneously available.
    # A+B and A-B can each vary in the unit disk after normalizing by the maximum anywhere.
    omega=np.pi*np.array([2.,1.])/lengths
    def phase(p):
        return omega*(p+lengths/2)
    def values(p):
        return np.cos(phase(p))
    spread=np.abs(u)+np.abs(v)
    def greatest(radius):
        # Closed intervals. Each extremum of either factor has a feasible point on the footprint or its boundary.
        lo=phase(center-spread-radius)
        hi=phase(center+spread+radius)
        hits=np.ceil(lo/np.pi)<=np.floor(hi/np.pi)
        return np.where(hits,1,np.maximum(abs(np.cos(lo)),abs(np.cos(hi))))
    def point(p):
        x=values(p)
        return dict(E_N_m=p.tolist(),factors=x.tolist(),squared=(x*x).tolist(),bound=float(max(abs(x))))
    # Symmetric uniform footprint average. cos^2(t)=(1+cos(2t))/2. Product of two sinc integrals.
    win=np.sinc(2*omega*u/np.pi)*np.sinc(2*omega*v/np.pi)
    def integral(p):
        return .5*(1+win*np.cos(2*phase(p)))
    power=integral(center)
    roots,weights=np.polynomial.legendre.leggauss(24)
    pts=center+roots[:,None,None]*u+roots[None,:,None]*v
    quadrature=np.einsum('i,j,ijc->c',weights,weights,values(pts)**2)/4
    np.testing.assert_allclose(quadrature,power,rtol=0,atol=1.e-12)
    def alternatives(n):
        radii=lengths/2-spread
        positions=np.linspace(-radii,radii,n)
        y=integral(positions)
        a,b=y.T
        counts=[int(np.sum(a>power[0])),int(np.sum(b>power[1]))]
        full=n*n
        exceed=full-int(np.sum(a<=max(power)))*int(np.sum(b<=max(power)))
        return dict(axis_n=n,domain_E_N_m=radii.tolist(),axis_above=counts,
                    fraction_higher_by_mode=[c/n for c in counts],any_mode_larger=exceed,
                    total=full,fraction_higher_best=exceed/full,best_by_mode=np.max(y,axis=0).tolist())
    # Continuous maximum under independent translations of each axis, in metres.
    def translate(r):
        lower=phase(center-r)
        upper=phase(center+r)
        unit=np.where(np.ceil(lower/np.pi)<=np.floor(upper/np.pi),1,np.maximum(abs(np.cos(lower)),abs(np.cos(upper))))
        biggest=.5*(1+win*(2*unit**2-1))
        assert np.min(win)>0
        return dict(error=r,center_amplitude=unit.tolist(),foot_amplitude=greatest(r).tolist(),mean_square=biggest.tolist())
    return dict(lengths_E_N_m=lengths.tolist(),center=point(center),north=point(center+v),south=point(center-v),
             ends='Midpoint on each short edge. Order of modes is second longitudinal, first transverse.',
             maximum_square_anywhere_each_mode=(greatest(0.)**2).tolist(),max_amplitude_anywhere=float(max(greatest(0.))),
             mean_square_each=power.tolist(),average_bound=max(power),quadrature=quadrature.tolist(),
             translate=[translate(r) for r in [0.,.1,.25,.5]],
             feasible_centers=[alternatives(n) for n in [101,501,2001]],
             alignment='Keep offset relative to the room center, orientation and physical box sizes.')


def proof():
    room,c,u,v=box()
    fixed=[bound(d,c,u,v) for d in [room,np.array([10.468,5.234]),np.array([10.,5.2])]]
    # Changing the dimensions also allows preserving the west and north clearances, or the fractional placement on the old plan.
    d=np.array(PAGE46[:2])
    southshift=(d-room)/2*np.array([-1.,1.])
    alt1=bound(d,c+southshift,u,v)
    alt1['alignment']='Keep distance from west and north.'
    alt2=bound(d,c*d/room,u*d/room,v*d/room)
    alt2['alignment']='Stretch the entire surveyed plan to the dimensions on p46, including the box.'
    return dict(source_inch=dict(width=38.50,outer_length=89.62,pair_at_N=[48.35,50.06],pair_at_W=[53.32,56.54],pair_at_S=[67.62,68.06]),
        half_width_E_N_m=u.tolist(),half_length_E_N_m=v.tolist(),cases=fixed+[alt1,alt2],
        argument=[
         'Rigid rectangular room. Compare only c=cos(2 pi x/L), d=cos(pi y/W) measured from perpendicular walls. For complex weights A,B take P=A c+B d.',
         'All four corners of the coefficient square c,d in [-1,1] occur in the room. The largest |P| is M=max(|A+B|,|A-B|) by convexity.',
         'Set S=(A+B)/M, T=(A-B)/M. Both complex magnitudes are at most 1. P/M=S(c+d)/2+T(c-d)/2.',
         'By the triangle inequality |P|/M <= (|c+d|+|c-d|)/2 = max(|c|,|d|). This is sharp by selecting one of the two modes.',
         'For spatial mean |P/M|^2 the same substitution gives a convex quadratic in S and T. Its maximum can be attained at |S|=|T|=1. The only phase term is a real number times Re(S conjugate(T)). It reaches its maximum at S=T or S=-T. Thus the largest attainable area average is the larger of mean c^2 and mean d^2.',
         'Each admissible center keeps the footprint inside the room. Translation samples are uniform per axis including both endpoints, not independent observations or probabilities.',
         'The modes are exactly coincident on p45 only. For unequal frequencies this is a generous two-coefficient envelope, not a prediction of which frequencies are present. Page 46 itself shows only the long-axis mode. The ideal pressure is independent of vertical position for this pair.',
         'A stone scatterer, water coupling, leakage or a different mode can change the real sound. This bound is confined to the pair in the rectangular model without scattering by the box. No surveys here fix an original burial position.'])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('slides',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    pat,rgb=src.arrays(a.slides,[281,286])
    sums=[hashlib.sha256(z.tobytes()).hexdigest() for z in (pat,rgb)]
    assert sums==['cad81d20beefdf4d278a952493f96d789816f7a93645d48fed3680999184d096','90589b43815a25d329d4a39853ceb0ff92cb07d6d1b52fee2271472eac00edc2']
    out=dict(sources=SOURCES,plan=PLANS,native_sha=sums,table=page45(),graph=read_screen(rgb),bound=proof())
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(out['table']['rows_complete'],out['graph']['comparisons'][0]['matched'],out['bound']['cases'][0]['center'])


if __name__=='__main__':
    main()

