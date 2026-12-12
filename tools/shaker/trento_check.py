"""Trial 4, follow-up to the methods fixed on the earlier five public scenes."""
# use plotted ground velocities at their own timestamps. Amplitude comparison does not fit an absolute phase shift.
import argparse, sys
from pathlib import Path
import numpy as np
from scipy.signal import lombscargle
from scipy.signal.windows import tukey
from scipy.optimize import brentq
from fetch import HERE,read,dump,sha,collect,meta
from extract import verify_lock,observe
from assess import trial
from giza_line import quality_summary

SELECTION='39a38ba00c5d8054b0b4ccbf4a6172c36a91ff3258240d4a0f45709d7a521b96'
F=np.array([1.8,2.,2.2])

def component(t,y,velocity=False,trend=True):
    a=2*np.pi*t[:,None]*F
    B=[np.ones_like(t)]
    if trend:B.append(t-t.mean())
    b=np.column_stack([*B,np.cos(a),np.sin(a)])
    coef=np.linalg.lstsq(b,y,rcond=None)[0]
    amp=np.hypot(coef[-6:-3],coef[-3:])
    if velocity:amp=amp/(2*np.pi*F)
    rss=np.sum((y-np.einsum('ij,j->i',b,coef))**2)
    return dict(peak_mm=amp,approx_rms_mm=np.linalg.norm(amp)/np.sqrt(2),
             n=len(t),start_end_s=[t.min(),t.max()],fraction_of_centered_energy_fit=1-rss/np.sum((y-y.mean())**2))

def ground_from_pdf(path):
    import fitz
    assert sha(path.read_bytes())==read(HERE/'sources.json')['sha256_pdf']
    with fitz.open(path) as doc:
        drawings=doc[12].get_drawings()
    boxes=[u['rect'] for u in drawings if u['type']=='f' and len(u['items'])==1 and
           u['items'][0][0]=='re' and 150<u['rect'].width<250 and 85<u['rect'].height<180]
    assert len(boxes)==4
    box=boxes[2]
    strokes=[u for u in drawings if u['type']=='s']
    xt=[];yt=[];curves=[]
    for d in strokes:
        r=d['rect']
        if abs(r.y1-box.y1)<.01 and r.width<.001 and 1<r.height<5 and box.x0-.01<=r.x0<=box.x1+.01:xt.append(r.x0)
        if abs(r.x0-box.x0)<.01 and r.height<.001 and 1<r.width<5 and box.y0-.01<=r.y0<=box.y1+.01:yt.append(r.y0)
        if r.intersects(box) and r.width>150 and len(d['items'])>50 and tuple(d['color'])==(0,0,0):curves.append(d['items'])
    items,=curves
    assert all(a[0]=='l' and a[2]==b[1] for a,b in zip(items,items[1:]))
    px=np.array([v[1] for v in items]+[items[-1][2]])
    def axis(ticks,start,step):
        a=np.arange(len(ticks))*step+start
        g=np.poly1d(np.polyfit(ticks,a,1))
        assert len(ticks)>=3 and max(abs(g(ticks)-a))<.002*step
        return g
    t=axis(sorted(xt),5,5)(px[:,0])
    y=axis(sorted(yt,reverse=True),-8,2)(px[:,1])
    assert np.all(np.diff(t)>0) and 15<np.ptp(t)<17
    return component(t,y,True)|dict(velocity_rms_mm_s=np.sqrt(np.mean(y**2)),source="Vattulainen et al. Fig. 12, black vector curve. Sampled plotting coordinates.")

def prior_three_row(d,z,candidate,t):
    # Secondary earlier trial 5 readout. Use exactly three rows and an 80-pixel azimuth half-width.
    img=np.load(d/f't{t}.npy',allow_pickle=False)
    r,c=np.asarray(candidate)-read(d/f't{t}.json')['origin']
    kt=lambda time:z['Grid/Row/KCtr']*np.tan(np.polynomial.polynomial.polyval(time,z['pfa']))
    lo,hi=sorted(brentq(lambda v:kt(v)-z['PFA/'+a],0,z['Timeline/CollectDuration']) for a in ('Kaz1','Kaz2'))
    time=np.linspace(lo+.08*(hi-lo),hi-.08*(hi-lo),501)
    pixels=img[r-1:r+2,c-80:c+81]
    profile=np.sum(pixels*pixels[:,80,None].conj(),axis=0)
    rot=np.exp(-2j*np.pi*np.outer(kt(time),np.arange(-80,81)*z['Grid/Col/SS']))
    response=np.sum(rot*(tukey(161,.2)*profile),axis=1)
    y=np.unwrap(np.angle(response))*1000/(2*np.pi*z['Grid/Row/KCtr'])
    y-=np.polyval(np.polyfit(time,y,2),time)
    grid=np.linspace(.5,4,701)
    q=lombscargle(time,y,2*np.pi*grid,normalize=True)
    return dict(peak=grid[q.argmax()],score=q.max(),rms_mm=np.sqrt(np.mean(y*y)),
                components=component(time,y,False,False))

def check(d,pdf,ref):
    v,w=trial(4,d)
    z=meta((d/'t4.xml').read_bytes())
    with np.load(d/'shaker4.npz',allow_pickle=False) as n:
        time=n['direct_time']
        mm=n['direct_mm'][:,0]
        band=n['adjacent_times']
        valid=(time>=band.min())&(time<=band.max())
        quality=quality_summary(time[valid],n['direct_mm'][valid,:33]*(2*np.pi*z['Grid/Row/KCtr']/1000))
        ground=ground_from_pdf(pdf)
        radar=component(time,mm)
        central=component(time[valid],mm[valid])
    relative=radar['peak_mm']/ground['peak_mm']
    old=prior_three_row(d,z,ref['selected']['row_col'],4)
    out=dict(trial=4,protocol_sha256=sha((HERE/'trento_lock.sha256').read_bytes()),selection_sha256=SELECTION,
        program_sha256=sha(Path(__file__).read_bytes()),frequency_order_hz=F,measure=v,phase_quality=quality,
        ground_figure=ground,direct_mm=radar,direct_central=central,amplitude_ratio_full_to_ground_plot=relative,earlier_three_row_method=old)
    p=d/'t5.xml'
    if p.exists() and (d/'t5.npy').exists():
        rep=prior_three_row(d,meta(p.read_bytes()),[13642,42859],5)
        assert abs(rep['peak']-1.97)<.0001
        out['test5_positive_replay']=rep
    dump(d/'trento_result.json',out)
    dump(d/'trento_profiles.json',w)
    for name in ('main','line','same_time_line'):
        print(name,v[name]['peak_hz'],v[name]['rank_2hz'],v[name]['both'])
    print('Three components in mm, ground and recovered',ground['peak_mm'],radar['peak_mm'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--pdf',type=Path,required=True)
    p.add_argument('--replay',type=Path,default=HERE.parent/'replay')
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args()
    verify_lock(a.replay)
    sys.path.insert(0,str(a.replay.resolve()))
    import measure
    d=a.folder
    assert sha((d/'selection4.json').read_bytes())==SELECTION
    v=read(d/'selection4.json')
    if not a.check_only:
        collect(v['input'],d)
        observe(d,v['input'],measure)
    check(d,a.pdf,v)

