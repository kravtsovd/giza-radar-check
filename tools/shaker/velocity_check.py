"""Check the held velocity and full-trace peak in a separate computation.
Figures 9-17, table 1, section IV in https://github.com/kravtsovd/giza-radar-check/issues/4
"""
from velocity import np, Path, signal, ground, read, si, sha, HERE, dump, argparse
from scipy import stats
def single(i,q,pdf):
    t,v=ground(pdf,q)
    u=np.diff(t)
    rms=np.sqrt(np.mean(v*v))
    return dict(i=i,figure=i+8,points=len(v),mean_spacing_s=u.mean(),mad_s=np.median(abs(u-np.median(u))),
        velocity_rms_mm_s=rms,max_abs_velocity_mm_s=float(max(abs(v))),table1_rms=[64.11,20.70,6.66,2.34,1.31,1.46,0.66,12.47,26.53][i-1])
def run(d,pdf,out):
    _,settings,_=si.config(d)
    extras=[(1,1,1,-150,50,6.04),(6,4,2,-4,2,14.70),(7,6,2,-3,1,14.79)]
    for i,x,s,y,p,T in extras:
        settings[i]=dict(number=i,first_x_tick=x,x_step_s=s,first_y_tick=y,y_step_mm_s=p,observing_time_s=T)
    survey=[single(i,settings[i],pdf) for i in range(1,10)]
    inputs=d/'velocity.json'
    results=read(inputs)
    assert results['paper_sha256']==sha(pdf.read_bytes())
    assert results['code_sha256']==sha((HERE/'velocity.py').read_bytes())
    error=[];checks=0
    # separate Pearson, frequency and RMS checks use the saved measured velocity, and the ground plot at its own times.
    for k,trial in results['trials'].items():
        i=int(k)
        t,v=ground(pdf,settings[i])
        t=t-(t[0]+t[-1])/2
        u=np.array(trial['target_series']['t'])
        for name,row in trial['tests'].items():
            y=np.array(trial['target_series'][name.split('_')[0]+'_mm_s'])
            if 'opposite' in name:y=-y
            if 'reversed' in name:y=y[::-1]
            neg=np.where(u<-.095)[0]
            pos=np.where(u>.095)[0]
            lags=np.linspace(-.5,.5,501)
            g=np.interp(u[neg]+lags[:,None],t,v)
            g-=g.mean(axis=1)[:,None]
            y0=y[neg]-y[neg].mean()
            corr=np.sum(g*y0[None,:],axis=1)/np.sqrt((y0**2).sum()*(g**2).sum(axis=1))
            lag=lags[corr.argmax()]
            gt=np.interp(u+lag,t,v)
            c=stats.pearsonr(gt[pos],y[pos]).statistic
            ratio=np.linalg.norm(y[pos]-gt[pos])/np.linalg.norm(gt[pos])
            error.extend([abs(lag-row['lag_s'][0]),abs(c-row['corr_test'][0]),abs(ratio-row['error_ratio'][0])])
            assert row['beaten']==sum(c-h>1e-12 for h in row['corr_test'][1:])
            for sig,label in [(y,'velocity'),(gt,'ground')]:
                freq=np.linspace(.5,5,451)
                def explained(f):
                    phase=2*np.pi*f*u
                    A=np.column_stack([np.ones_like(u),np.cos(phase),np.sin(phase)])
                    return -np.linalg.lstsq(A,sig,rcond=None)[1][0]
                p=np.array([explained(f) for f in freq])
                z=row['peak_'+label]
                assert abs(z['hz']-freq[p.argmax()])<1e-10
                checks+=1
    assert max(error)<1e-11
    print('largest difference',max(error),'peak checks',checks,[round(x['mean_spacing_s'],5) for x in survey])
    dump(out,dict(source_sha256=sha(inputs.read_bytes()),program=sha(Path(__file__).read_bytes()),
        max_metric_difference=max(error),peak_checks=checks,vertices=survey))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['folder','pdf','out']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    run(a.folder,a.pdf,a.out)

