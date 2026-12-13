"""Extract the frequency grid and velocity checks in EVACES Figure 6, pp. 8-9.
Table 3 source https://strathprints.strath.ac.uk/92689/1/Lotti-etal-EVACES-2025-Vibration-based-Structural-Health-Monitoring.pdf
"""
from bridge_plots import fitz,sha,np,Path,centroid,path,correlation,argparse,dump
from bridge_map import HEADER
from scipy.signal import windows

MARKS=((7,82,48,67,2,87,121),(8,40,3,23,1,45,79),(8,122,88,107,2,127,161),(8,207,170,189,1,212,246))
TABLE=[(4.950,1.925,.550,.46,.44),(4.667,1.922,1.235,.47,.45),(4.950,1.787,1.512,.39,.43),(4.808,1.717,1.030,.33,.31)]


def read_ev(pdf,i):
    pr,z,x0,y0,ys,ft,fp=MARKS[i]
    d=pdf[pr].get_drawings()
    ot=centroid(d[x0])[0]
    st=(centroid(d[x0+4])[0]-ot)/8
    ov=centroid(d[y0])[1]
    sv=(ov-centroid(d[y0+1])[1])/ys
    of=centroid(d[ft])[0]
    sf=(centroid(d[ft+4])[0]-of)/4
    arrays=[path(d,j) for j in (z+1,z,fp+1,fp)]
    return ([np.c_[(q[:,0]-ot)/st,(ov-q[:,1])/sv] for q in arrays[:2]]+
            [np.c_[(q[:,0]-of)/sf,-q[:,1]] for q in arrays[2:]])


def retrieve(src):
    f=src/'evaces-bridge.pdf'
    assert sha(f.read_bytes())==HEADER
    with fitz.open(f) as pdf:
        return [read_ev(pdf,i) for i in range(4)]


def shape_fit(q,plot,radar):
    # PDF clipping adds a point on the y-axis. The odd radar record starts half a bin beyond it.
    n=len(q)
    s=plot[1:] if radar else plot[1:-1]
    bins=np.arange(len(s),dtype=float)
    half=bool(radar and n%2)
    if half:bins+=1
    x=bins-.5*half
    df=float(np.sum(s[:,0]*x)/np.sum(x*x))
    error=float(abs(x*df-s[:,0]).max())
    rate=df*n
    pairs=[]
    for symmetric in (True,False):
        for name in ['boxcar','hann','hamming','blackman','bartlett','triang','blackmanharris','nuttall','parzen','cosine','flattop']+[('tukey',j/20) for j in range(1,20)]:
            w=windows.get_window(name,n,fftbins=not symmetric)
            u=abs(np.fft.rfft(q[:,1]*w))/n
            shape=correlation(s[:,1],u[bins.astype(int)])
            pairs.append(dict(window=str(name),symmetric=symmetric,r=shape,peak=int(u.argmax())))
    best=max(pairs,key=lambda p:p['r'])
    peak=best['peak']
    read=float(s[s[:,1].argmax(),0])
    return dict(n=n,drawn_points=len(s),rate_from_bins=rate,rate_from_dots=float((n-1)/np.ptp(q[:,0])),
                grid_max_error=error,peak_index=peak,offset_bins=-.5*half,drawn=read,peak_hz=df*peak,
                best=best,boxcar=pairs[0],hamming=pairs[2],pairs=pairs)


def run(src):
    columns=[]
    for i,(p,g,s,v) in enumerate(retrieve(src)):
        h=shape_fit(p,s,True)
        c=shape_fit(g,v,False)
        g_interp=np.interp(p[:,0],g[:,0],g[:,1])
        match=correlation(g_interp,p[:,1])
        sp=correlation(abs(np.fft.fft(g_interp)),abs(np.fft.fft(p[:,1])))
        n=len(p)
        sample=TABLE[i]
        columns.append(dict(example=i+1,table_rate=sample[0],radar=h,sensor=c,first_s=float(p[0,0]),last_s=float(p[-1,0]),
                  plotted_ground_start_s=float(g[0,0]),plotted_ground_end_s=float(g[-1,0]),reported_hz=sample[1],
                  reported_second_hz=sample[2],coefficient_differences=[match-sample[3],sp-sample[4]],
                  last_plus_first_width_s=float(2*p[0,0]+p[-1,0]),bin_hz=float(h['rate_from_bins']/n)))
    return columns


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--sources',type=Path,required=True)
    opt=p.parse_args()
    rows=run(opt.sources)
    for q in rows:
        h=q['radar']
        print(h['n'],h['best'],np.round([h['drawn'],h['peak_hz'],q['sensor']['best']['r']],7),q['coefficient_differences'])
    dump(opt.folder/'conference.json',rows)
