"""Six public shaker records. Compare a radial phase measurement against the plotted ground curve.
https://doi.org/10.1109/ACCESS.2026.3652346, Figs. 10-13, 16 and 17. See sources.json and spot_plan.json.
"""
from echo import np,Path,meta,layout,HERE,sha,read,dump
import spot_input as si
import argparse

def ground(path,q):
    import fitz
    assert sha(path.read_bytes())==read(HERE/'sources.json')['sha256_pdf']
    i=q['number']-1
    with fitz.open(path) as doc:
        ink=doc[11+i//2].get_drawings()
    boxes=[u['rect'] for u in ink if u['type']=='f' and len(u['items'])==1 and
           u['items'][0][0]=='re' and 150<u['rect'].width<250 and 85<u['rect'].height<180]
    box=boxes[2*(i%2)]
    xt=[];yt=[];curves=[]
    for d in ink:
        if d['type']!='s':continue
        r=d['rect']
        if abs(r.y1-box.y1)<.01 and r.width<.001 and 1<r.height<5 and box.x0-.01<=r.x0<=box.x1+.01:xt.append(r.x0)
        if abs(r.x0-box.x0)<.01 and r.height<.001 and 1<r.width<5 and box.y0-.01<=r.y0<=box.y1+.01:yt.append(r.y0)
        if r.intersects(box) and r.width>150 and len(d['items'])>50 and tuple(d['color'])==(0,0,0):curves.append(d['items'])
    items,=curves
    assert all(a[0]=='l' and a[2]==b[1] for a,b in zip(items,items[1:]))
    px=np.array([v[1] for v in items]+[items[-1][2]])
    def axis(ticks,start,step):
        labels=np.arange(len(ticks))*step+start
        g=np.poly1d(np.polyfit(ticks,labels,1))
        assert len(ticks)>=3 and max(abs(g(ticks)-labels))<.002*step
        return g
    t=axis(sorted(xt),q['first_x_tick'],q['x_step_s'])(px[:,0])
    v=axis(sorted(yt,reverse=True),q['first_y_tick'],q['y_step_mm_s'])(px[:,1])
    assert np.all(np.diff(t)>0) and abs(np.ptp(t)-q['observing_time_s'])<.5
    return t,v

from scipy import fft, sparse, signal
from scipy.signal.windows import tukey
from extract import source_files

PLAN='https://github.com/kravtsovd/giza-radar-check/issues/4#issuecomment-7691085666'
TWO=2.*np.pi
CELL=(33,513)
OFF=np.arange(-5,6)/10.
LAGS=np.arange(-250,251)*.002
FREQ=np.arange(50,501)*.01
SPACING=.020
def pick(img,target,step):
    hh,ww=np.array(CELL)//2
    mag=abs(img).astype(float)
    mag[:hh,:]=mag[-hh:,:]=mag[:,:ww]=mag[:,-ww:]=-np.inf
    candidates=[target]
    r,c=np.ogrid[:len(mag),:mag.shape[1]]
    for k in range(32):
        i,j=candidates[-1]
        mag[((r-i)*step[0])**2+((c-j)*step[1])**2<(16 if k else 32)**2]=-np.inf
        q=np.unravel_index(mag.argmax(),mag.shape)
        assert np.isfinite(mag[q])
        candidates.append(q)
    return np.array(candidates)

def axis(n,ss,a,b):
    k=fft.fftfreq(n,ss)
    lo=max(-.5/ss,a)
    hi=min(.5/ss,b)
    pad=.035*(hi-lo)
    inside=(k>lo+pad)&(k<hi-pad)
    return k[inside],np.flatnonzero(inside),(lo+pad,hi-pad)

def kernel(tg,ts,sd):
    order=np.argsort(ts)
    entries=[];weights=[];bounds=[0]
    for u in tg:
        a,b=np.searchsorted(ts[order],[u-4*sd,u+4*sd])
        k=order[a:b]
        v=np.exp(-.5*((ts[k]-u)/sd)**2)
        assert len(v)>0
        weights.extend(v/v.sum())
        entries.extend(k)
        bounds.append(len(entries))
    return sparse.csr_matrix((weights,entries,bounds),shape=(len(tg),len(ts)))

# the magnitude comparator uses the same subpixel, clock and complex mean as the phase channel.
def radar(x,pt,z,plot_seconds,center_clock=False):
    g=layout(z,dict(radial_rms_mm=0))
    dr,da=z['Grid/Row/SS'],z['Grid/Col/SS']
    nr,na=CELL
    points=pick(x,pt,(dr,da))
    y=np.stack([x[u-nr//2:u+nr//2+1,v-na//2:v+na//2+1] for u,v in points])
    y=y*tukey(nr,.33)[None,:,None]*tukey(na,.33)[None,None,:]
    img=fft.fft2(fft.ifftshift(y,axes=(-2,-1)),workers=1)
    k=g['kr']
    r,ir,_=axis(nr,dr,g['lo']-k,g['hi']-k)
    a,ia,az=axis(na,da,g['start'],g['end'])
    t=lambda u:np.interp(u,g['slope'],g['t'])
    lo,hi=sorted(t(np.array([g['start'],g['end']])/k))
    c=(lo+hi)*.5
    valid=min(abs(t(az[0]/k)-c),abs(t(az[1]/k)-c))
    half=min(.4*min(hi-lo,plot_seconds),.5*plot_seconds-.5,valid-.16)
    n=int(np.floor(half/SPACING))
    times=np.arange(-n-4,n+5)*SPACING
    sl=a[None,:]/(k+r[:,None])
    keep=(sl>=g['slope'][0])&(sl<=g['slope'][-1])
    ts=t(np.broadcast_to(a/k,sl.shape) if center_clock else sl)-c
    zeta=img[:,ir[:,None],ia[None,:]]*keep[None]
    E=np.exp(1j*TWO*dr*OFF[:,None]*r)
    D=np.exp(1j*TWO*da*a[:,None]*OFF)
    with np.errstate(all='ignore'):heat=abs((E@zeta)@D)
    assert np.isfinite(heat).all()
    i,j=np.divmod(heat.reshape(len(points),-1).argmax(axis=1),len(OFF))
    volts=(zeta*E[i,:,None]*D[:,j].T[:,None,:])[:,keep]
    np.testing.assert_allclose(abs(volts.sum(1)),heat.max(axis=(1,2)),rtol=1.e-10)
    op=kernel(times,ts[keep],SPACING)
    avg=op.dot(volts.T)
    np.testing.assert_allclose(op.dot(np.ones(keep.sum())),1.,atol=1.e-12)
    norm=avg/np.mean(avg,axis=0)
    scale=1000/(TWO*k)
    channels={'phase':-np.angle(norm)*scale,'magnitude':(abs(norm)-1)*scale}
    vel={key:signal.savgol_filter(d,9,3,deriv=1,delta=SPACING,axis=0)[4:-4] for key,d in channels.items()}
    quality=abs(avg.mean(axis=0))/abs(avg).mean(axis=0)
    meta=dict(mean_to_absolute=quality,seconds_clock=[lo,hi],seconds_covered=[times[4],times[-5]],
        radial_carrier=k,polar_cells=int(keep.sum()),interval=SPACING,clock_center=c,
        support_per_time=[int(np.min(np.diff(op.indptr))),int(np.max(np.diff(op.indptr)))],
        branch_jumps=(abs(np.diff(np.angle(norm),axis=0))>np.pi).sum(axis=0),
        static_fractional_offset=np.column_stack([OFF[i],OFF[j]]))
    return times[4:-4],vel,meta,points

def unit(v):
    p=v-v.mean(axis=0)
    return p/np.linalg.norm(p,axis=0)
def rms(v):return np.sqrt(np.mean(v*v,axis=0))
def peak(t,v):
    th=TWO*np.outer(t,FREQ)
    x=unit(np.cos(th))
    y=unit(np.sin(th))
    assert max(abs((x*y).sum(axis=0)))<1.e-10
    w=unit(v)
    q=np.sum(x*w[:,None],axis=0)**2+np.sum(y*w[:,None],axis=0)**2
    assert np.isfinite(q).all() and max(q)<=1+1.e-12
    k=int(q.argmax())
    return dict(hz=float(FREQ[k]),rsq=q[k])

def match(t,Y,clock,v):
    lo,hi=clock[0],clock[-1]
    tmid=(lo+hi)/2
    assert t[0]+tmid+LAGS[0]>=lo and t[-1]+tmid+LAGS[-1]<=hi
    curves=np.interp(t[:,None]+tmid+LAGS,clock,v)
    first=t<=-.099999
    second=t>=.099999
    def cor(keep):
        with np.errstate(all='ignore'):p=unit(curves[keep]).T@unit(Y[keep])
        assert np.isfinite(p).all()
        return p
    tr=cor(first);te=cor(second);all_corr=cor(np.ones(len(t),bool))
    k=tr.argmax(0)
    cols=np.arange(Y.shape[1])
    raw=Y[second]
    ref=curves[second][:,k]
    q=te[k,cols]
    err=rms(raw-ref)/rms(ref)
    ratio=rms(raw)/rms(ref)
    wins=int(np.sum(q[0]>q[1:]))
    np.testing.assert_allclose(np.corrcoef(raw[:,0],ref[:,0])[0,1],q[0],atol=1.e-10)
    p0=peak(t,Y[:,0]);p1=peak(t,curves[:,k[0]])
    full=all_corr.max(axis=0)
    return dict(pass_check=bool(q[0]>=.7 and err[0]<=.75 and wins>=31),beaten=wins,lag_s=LAGS[k],corr_train=tr[k,cols],
        corr_test=q,velocity_rmse_mm_s=rms(raw-ref),error_ratio=err,rms_ratio=ratio,reference_rms_mm_s=rms(ref[:,0]),
        without_delay=all_corr[len(LAGS)//2],later_without_delay=te[len(LAGS)//2],
        full_optimized_corr=full,full_optimized_lag=LAGS[all_corr.argmax(0)],peak_velocity=p0,
        peak_ground=p1,bin_hz=1/np.ptp(t),peak_pass=bool(abs(p0['hz']-p1['hz'])<=1/np.ptp(t)),n_train=int(first.sum()),n_test=int(second.sum()))

def analysis(folder,pdf,i,row,q):
    x,z,j=source_files(folder,row)
    pt=np.asarray(row['candidate_row_col'])-np.asarray(j['origin'])
    u,v=ground(pdf,q)
    t,data,qa,pts=radar(x.T,pt,z,np.ptp(u))
    scores={}
    for name,V in data.items():
        for run,y in [('positive',V),('opposite',-V),('reversed',V[::-1]),('reversed_opposite',-V[::-1])]:
            scores[name+'_'+run]=match(t,y,u,v)
    src=dict(test=i,fig=8+i,sicd=row['url'],chip=j['chip_sha256'],header=row['xml_sha256'],position_rc=pts+j['origin'])
    plot=dict(vertices=len(v),first_last_s=[u[0],u[-1]],median_interval_s=np.median(np.diff(u)),rms_mm_s=rms(v),peak_abs_mm_s=max(abs(v)))
    print('Trial',i,len(v),round(np.ptp(t),2),qa['branch_jumps'][0],round(qa['mean_to_absolute'][0],3),flush=True)
    for mode in ('phase_positive','phase_opposite','phase_reversed','phase_reversed_opposite','magnitude_positive'):
        p=scores[mode]
        print(mode,*[round(p[a][0],4) for a in ['lag_s','corr_train','corr_test','error_ratio','rms_ratio','without_delay','full_optimized_corr']],p['beaten'],p['peak_velocity']['hz'],p['peak_ground']['hz'],p['pass_check'],flush=True)
    return dict(source=src,plot=plot,aperture=qa,tests=scores,
        target_series=dict(t=t,phase_mm_s=data['phase'][:,0],magnitude_mm_s=data['magnitude'][:,0]))

def run(folder,pdf,out):
    _,settings,cases=si.config(folder)
    rows={i:analysis(folder,pdf,i,cases[i],q) for i,q in settings.items()}
    assert list(rows)==[2,3,4,5,8,9]
    for name in rows[2]['tests']:
        winners=[i for i,r in rows.items() if r['tests'][name]['pass_check']]
        tones=[i for i,r in rows.items() if r['tests'][name]['peak_pass']]
        print(name,winners,tones)
    dump(out,dict(plan=PLAN,source=read(HERE/'sources.json')['paper'],paper_sha256=sha(pdf.read_bytes()),
        code_sha256=sha(Path(__file__).read_bytes()),trials=rows))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['folder','pdf','out']:parser.add_argument('--'+key,type=Path,required=True)
    a=parser.parse_args()
    run(a.folder,a.pdf,a.out)

