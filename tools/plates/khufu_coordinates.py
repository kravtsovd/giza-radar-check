"""Test one reading of the axes against the ground and the movie.
See https://github.com/kravtsovd/giza-radar-check/issues/29#issuecomment-7676455817. All heights here belong to the artist's reconstruction.
"""
# the left-image coordinate and the two movie lines are fixed before testing intercepts.
from pathlib import Path
import numpy as np
import json,hashlib
ROOT=Path(__file__).resolve().parent
def data(s,sha=None):
    raw=(ROOT/('khufu_'+s+'.json')).read_bytes()
    if sha:assert hashlib.sha256(raw).hexdigest()==sha
    return json.loads(raw)

P=data('coordinates_plan','3c2e4a3d31160b3257f794b3afd95c9ba5784eb0de96c65df7604f12fccad992')
G=data('ground',P['ground_sha256'])
L=data('lines',G['source']['trace_json_sha256'])
M=data('metric','4b67582d35822ad3cfad083c7885416edc7b0b594489c0042437499a8c3bc434')
S=data('slope','cfadc70f905baba18c474897ddc9d1f063ccbb01451b6446a52c6400af12fb8b')
D=data('ratio','684942ed0daa3fa54deac355b80c2e573f63e80d1eb643246f90f308aff7bd45')
W=data('maps_plan')['bounds_xyxy_exclusive']
KEY='ground_equivalent_endpoint_EN_m_relative_to_local_origin'

def summary(a):
    return [float(a.min()),float(np.median(a)),float(a.max())]

def predict(src,height,south,tick,delta,method):
    xx=src.ravel()
    yy=height.ravel()
    ss=np.tile(south,2)
    train=np.tile(tick//20%2==0,2)
    held=~train
    if method in ('equal','one'):
        opt=[]
        for sign in (1,-1):
            q=sign*(delta if method=='equal' else 1.)
            const=np.mean((yy-q*xx)[train])
            opt.append((np.mean((yy-q*xx-const)[train]**2),[const,q,0.]))
        par=min(opt)[1]
    else:
        v=np.column_stack((np.ones_like(xx),xx,ss))
        n=3 if method=='shear' else 2
        p=np.linalg.lstsq(v[train,:n],yy[train],rcond=None)[0]
        par=np.pad(p,(0,3-n))
    z=par[0]+par[1]*xx+par[2]*ss
    def loss(mask):
        return float(np.mean((z[mask]-yy[mask])**2)**.5)
    return dict(q=float(par[1]),offset=float(par[0]),shear_south=float(par[2]),
                train_rmse=loss(train),test_rmse=loss(held),test_points=int(held.sum()),
                test_median_absolute=float(np.median(abs(z[held]-yy[held]))),
                test_error_mean_by_line=(z-yy)[held].reshape(2,-1).mean(axis=1).tolist())

def section(n,ctrl,rev,side,variant='free'):
    coordinate=np.array(ctrl[KEY],float)
    if rev:coordinate=coordinate[::-1]
    left,_,right,_=W[n]
    axis=S['plots'][n]
    x,y=axis['axis_x'],axis['axis_y']
    ticks=np.arange(100,451)
    start=(left-x[1])/x[0]
    span=(right-left-1)/x[0]
    step=ctrl['projected_length_m']/span
    def ground(k):
        return coordinate[0]+((np.asarray(k)-start)/span)[...,None]*(coordinate[1]-coordinate[0])
    def location(k):return 115.2-ground(k)[...,1]
    south=location(ticks)
    model=M['models'][variant]
    st=model['stairs'][side]
    up=np.array([st['x_first_last_m'],np.array(st['y_marks_m'])[[0,-1]],st['floor_range_m']]).T
    down=np.array(model['objects'][side]['axis_ends_m'])
    a=np.stack([up[0],down[0]])
    b=np.stack([up[1],down[1]])
    az=(b[:,2]-a[:,2])/(b[:,1]-a[:,1])
    ax=(b[:,0]-a[:,0])/(b[:,1]-a[:,1])
    bz=a[:,2]-az*a[:,1]
    bx=a[:,0]-ax*a[:,1]
    intersection=(bz[1]-bz[0])/(az[0]-az[1])
    limits=[a[:,1].max(),b[:,1].min()]
    F=axis['bar']['arrow'][0]
    other=D['plots'][n]
    B=other['bar']['arrow'][0]
    slope=np.array([F['slope'],B['slope']])
    points=[np.array(d['tip']['axis']) for d in [axis,other]]
    org=np.array([t[1]+curve['tip_dy']-m*t[0] for t,curve,m in zip(points,[F,B],slope)])
    cross=(org[1]-org[0])/(slope[0]-slope[1])
    cross_south=float(location(cross))
    def fit(shift,methods):
        Y=south+shift
        ok=(Y>=limits[0])&(Y<=limits[1])
        if not np.any(ok):
            return dict(units=0)
        east=ground(ticks)[ok,0]
        xpos=bx[:,None]+ax[:,None]*Y[ok]
        gap=abs(xpos+east)
        yvals=bz[:,None]+az[:,None]*Y[ok]
        values=org[:,None]+slope[:,None]*ticks[ok]
        return dict(units=int(ok.sum()),south_m=summary(Y[ok]),east_m=summary(east),
            axis_gap_east_m=[summary(g) for g in gap],height_m=[summary(h) for h in yvals],
            ratios_by_axis=(az*(south[1]-south[0])/slope).tolist(),
            scores={name:predict(values,yvals,Y[ok],ticks[ok],step,name) for name in methods})
    shift=float(intersection-cross_south)
    return dict(tick_range=[start,start+span],step=step,profile_south_m=summary(south),
        paired_contrast=bool(other['bar']['relative'][0]['qualified']),movie_side=side,order_reversed=rev,
        movie_slopes=az.tolist(),movie_overlap=limits,movie_crossing_m=intersection,plot_crossing_x=cross,
        plot_crossing_south_m=cross_south,inside_plot=bool(start<=cross<=start+span),
        inside_movie=bool(limits[0]<=intersection<=limits[1]),displacement_m=shift,
        original=fit(0,['one','equal','free','shear']),moved=fit(shift,['free','shear']))
def main():
    result=dict(protocol_sha256=hashlib.sha256((ROOT/'khufu_coordinates_plan.json').read_bytes()).hexdigest(),
                step_bounds={},rows=[])
    for n,row in G['results'].items():
        low,high=L['figures'][n]['right_printed_ticks']['azimuth_depth_pixel']
        delta=high-low
        upper1=row['pick_jitter_sensitivity']['projected_length_m_p05_p95'][-1]
        rec=dict(tick_span=delta,upper_ground_step=row['projected_length_m']/delta,
                 p95_pick_step=upper1/delta)
        if 'footprint_proxy_check' in row:
            rec['alternative']=row['footprint_proxy_check']['projected_length_m']/delta
            rec['alternative_p95']=row['footprint_pick_jitter_sensitivity']['projected_length_m_p05_p95'][-1]/delta
        result['step_bounds'][n]=rec
    for n in ('31','32'):
        row=G['results'][n]
        for control,co in [('outside',row),('footprint',row['footprint_proxy_check'])]:
            for rev in (False,True):
                for side in ('left','right'):
                    for variant in M['models']:
                        r=section(n,co,rev,side,variant)
                        result['rows'].append(dict(figure=n,control=control,camera=variant,**r))
                        if not rev and variant=='free' and side==('left' if n=='31' else 'right'):
                            print(n,control,round(r['step'],4),round(r['displacement_m'],1),
                              [round(f['test_rmse'],3) for f in r['original']['scores'].values()],
                              [round(e[1],1) for e in r['original']['axis_gap_east_m']])
    (ROOT/'khufu_coordinates.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':main()
