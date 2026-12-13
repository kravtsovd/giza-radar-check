"""Read the vector marks in the two Glasgow passes. Publish fit errors, not figure artwork.
Source https://iris.unitn.it/handle/11572/491650 pp. 185-186, 188-189 in the PDF.
Transfer rule https://github.com/kravtsovd/giza-radar-check/issues/18#issuecomment-7665865448
"""
from bridge_native import fitz,Path,np,argparse,sha,dump,THESIS,centroid

# line and tick indices refer to the pinned vector objects, not OCR text.
# Ground curve, red dots, x=0 tick, y=0 tick, step in mm/s, location disk, spectrum start.
PARAMS={
    20:((79,87,51,71,1,9,150),(232,240,204,224,1,162,306),(385,393,359,378,2,318,456)),
    16:((82,104,52,74,1,9,232),(311,333,285,305,2,244,461),(549,571,517,539,1,473,696))}
PAGES={20:184,16:187}


def path(z,idx):
    line=z[idx]['items']
    assert all(v[0]=='l' for v in line)
    return np.array([line[0][1]]+[q[2] for q in line])


def multi(z,start,stop):
    return np.vstack([path(z,start)]+[path(z,j)[1:] for j in range(start+1,stop)])


def at(z,i,axis):
    return float(centroid(z[i])[axis])


def ticks(z,i,di,v0,v1,axis,value):
    return v0+(value-at(z,i,axis))*(v1-v0)/(at(z,i+di,axis)-at(z,i,axis))


def scatter(summary,day):
    a,b,n,x0,y0,f0=((77,150,10,55,50,142) if day==20 else (68,126,4,48,60,118))
    u,w=(100,500) if day==20 else (50,80)
    out={}
    for k in range(n):
        i,j=a+2*k,b+2*k
        r=ticks(summary,x0,4 if day==20 else 3,u,w,0,at(summary,i,0))
        t=ticks(summary,y0,2,0,1,1,at(summary,i,1))
        f=ticks(summary,f0,2,0,1,1,at(summary,j,1))
        assert abs(r-round(r))<.005 and abs(at(summary,i,0)-at(summary,j,0))<.005
        out[int(round(r))]=[t,f]
    return out


def series(z,day,i):
    n,first,tick,yzero,a,loc,spect=PARAMS[day][i]
    count=31 if day==20 else 93
    j=n+(3 if day==20 else 7)
    qty,tmax=(7,7) if day==20 else (8,16)
    pts=np.array([centroid(z[k]) for k in range(first,first+count)])
    projections=ticks(z,loc+11,5,100 if day==20 else 20,600 if day==20 else 120,1,at(z,loc,1))
    az=ticks(z,loc+3,2,4200 if day==20 else 4000,4600 if day==20 else 5000,0,at(z,loc,0))
    assert abs(projections-round(projections))<.004 and abs(az-round(az))<.004
    raw,blue,ground=[np.c_[ticks(z,tick,qty,0,tmax,0,v[:,0]),ticks(z,yzero,1,0,a,1,v[:,1])]
                        for v in (pts,multi(z,j,first),multi(z,n,j))]
    spectra=[]
    for k in (spect+1,spect):
        sp=path(z,k)[1:-1]
        # All six panels use the same x calibration within one day.
        fx=ticks(z,130 if day==20 else 210,4,0,2,0,sp[:,0])
        spectra.append(np.c_[fx,-sp[:,1]])
    return (int(round(projections)),int(round(az))),raw,blue,ground,spectra


def correlation(x,y):
    return float(np.corrcoef(x,y)[0,1])


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def fourier(q):
    t,y=q.T
    f=np.fft.rfftfreq(len(t),np.ptp(t)/(len(t)-1))
    a=abs(np.fft.rfft(y))/len(t)
    return f,a


def spectrum_fit(q,s):
    f,a=fourier(q)
    j=a.argmax()
    pick=int(s[:,1].argmax())
    err=s[:,0]-f[:len(s)]
    return dict(draw_peak=float(s[pick,0]),peak=float(f[j]),bin=int(j),df=float(f[1]),
                shape=correlation(a[:len(s)],s[:,1]),max_x_diff=float(abs(err).max()))


def sinc_eval(y,x):
    return np.sum(np.sinc(x[:,None]-np.arange(len(y)))*y[None,:],axis=1)


def observed(day,rows,summary):
    return [series(rows,day,i) for i in range(3)],scatter(summary,day)


def read_curves(src,day):
    pdf=src/'lotti-thesis.pdf'
    assert sha(pdf.read_bytes())==THESIS
    with fitz.open(pdf) as doc:
        z=doc[PAGES[day]].get_drawings()
        other=doc[PAGES[day]+1].get_drawings()
        return observed(day,z,other)


def common(tg,vg,t,v):
    keep=(tg>=t[0])&(tg<=t[-1])
    x=vg[keep]
    y=np.interp(tg[keep],t,v)
    return tg[keep],x,y


def scores(t,x,y,raw_rate):
    a,b=abs(np.fft.fft(x)),abs(np.fft.fft(y))
    f=abs(np.fft.fftfreq(len(t),np.ptp(t)/(len(t)-1)))
    keep=f<=raw_rate/2
    return dict(n=len(x),time=correlation(x,y),spectrum=correlation(a,b),rmse=rms(x-y),band=correlation(a[keep],b[keep]),
                keep=int(keep.sum()),energy_ground=float((a[keep]**2).sum()/(a*a).sum()),energy_radar=float((b[keep]**2).sum()/(b*b).sum()))


def measure(q,ref):
    pt,raw,blue,ground,spectra=q
    n=len(raw)
    rate=(n-1)/np.ptp(raw[:,0])
    raw_peak=fourier(raw)
    expect=sinc_eval(raw[:,1],np.linspace(0,n-1,n*20))
    times=np.linspace(raw[0,0],raw[-1,0],n*20)
    index=(blue[:,0]-times[0])/(times[1]-times[0])
    clipped=abs(np.rint(index)-index)>.03
    est=sinc_eval(raw[:,1],(blue[:,0]-raw[0,0])*rate)
    if len(blue)==n*20 and not clipped.any():est=expect
    diff=blue[:,1]-est
    t,x,y=common(ground[:,0],ground[:,1],blue[:,0],blue[:,1])
    sc=scores(t,x,y,rate)
    err=[sc['time']-ref[0],sc['spectrum']-ref[1]]
    return dict(point=pt,printed=ref,measured=sc,errors=err,passed=bool(max(abs(v) for v in err)<=.002),
                n=n,rate=float(rate),start=float(raw[0,0]),end=float(raw[-1,0]),ground_samples=len(ground),
                raw_peak=float(raw_peak[0][raw_peak[1].argmax()]),sinc=dict(n=len(blue),expected=n*20,off_grid=int(clipped.sum()),
                largest=float(abs(diff).max()),rms=rms(diff),within_grid=float(abs(diff[~clipped]).max())),
                radar=spectrum_fit(blue,spectra[0]),sensor=spectrum_fit(ground,spectra[1]))


def check(day,src):
    waves,markers=read_curves(src,day)
    table=[measure(q,markers[q[0][0]]) for q in waves]
    return dict(days=f'2024-05-{day}',markers=markers,table=table,passed=all(k['passed'] for k in table),
        measured_means=np.array(list(markers.values())).mean(axis=0))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--sources',type=Path,required=True)
    o=p.parse_args()
    result={}
    for day in (20,16):
        z=check(day,o.sources)
        result[str(day)]=z
        print(day,z['passed'],z['measured_means'])
        for k in z['table']:
            s=k['measured']
            print(k['point'],np.round(k['errors'],6),np.round([s['time'],s['spectrum'],s['band'],s['rmse']],5),k['sinc'])
    dump(o.folder/'charts.json',result)
