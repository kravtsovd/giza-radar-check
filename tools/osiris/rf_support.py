"""Support of the delivered X50 SLC, using the signed range Fourier coordinate.
Plan https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7665264611
Definitions https://sar.iceye.com/6.0.6/productFormats/metadata/
"""
from pathlib import Path
from hashlib import sha256
import argparse,json
import x50
import numpy as np

PLAN='https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7665264611'
OFFSETS=[-2100,-1300,0,1000,1800,2600]
HEIGHT,WIDTH=2048,1024
HERE=Path(__file__).resolve().parent

def digest(path):return sha256(path.read_bytes()).hexdigest()

def stamp():
    return {'plan':PLAN,'scene':x50.DESIGN['scene'],'inputs':x50.DESIGN['sha256'],
            'reader':digest(HERE/'x50.py'),'script':digest(Path(__file__))}

def axes(sc,h=HEIGHT,w=WIDTH):
    meta=sc.properties
    az=meta['iceye:processing_prf']
    rg=meta['iceye:acquisition_range_sampling_rate']
    assert abs(299792458./(2*rg)-meta['sar:pixel_spacing_range'])<.000001
    return np.fft.fftshift(np.fft.fftfreq(h,1/az)),np.fft.fftshift(np.fft.fftfreq(w,1/rg))

def tile(sc,offset,h=HEIGHT,w=WIDTH,idx=139):
    a,r=x50.locations(sc,offset)[idx]
    ul=(int(r-w//2),int(a-h//2))
    field=sc.read(ul,(w,h)).T.astype(np.complex128)
    assert np.isfinite(field).all() and np.vdot(field,field).real>0
    return field,[int(a),int(r)]

def fit(rows,fc,width):
    # include a free intercept. Each bin contributes once, independent of its total backscatter.
    x=np.array([r['center_Hz'] for r in rows])/fc
    result={}
    for var in ('lower_Hz','upper_Hz','width_Hz'):
        y=np.array([r[var] for r in rows])/width
        a,b=np.polynomial.polynomial.polyfit(x,y,1)
        total=((y-y.mean())**2).sum()
        score=0. if np.ptp(y)<1e-10 else 1-((a+b*x-y)**2).sum()/total
        result[var]=dict(intercept_Hz=float(a*width),slope=float(b),R2=float(score))
    return result

def report(sc,offset):
    f,where=tile(sc,offset)
    az,rg=axes(sc)
    meta=sc.properties
    bw=meta['iceye:processing_bandwidth_azimuth']
    carrier=meta['sar:center_frequency']
    field=f*np.hanning(len(az))[:,None]*np.hanning(len(rg))[None,:]
    val=np.fft.fftshift(np.fft.fft2(field))
    p=abs(val)**2
    df=meta['iceye:processing_prf']/len(az)
    dk=meta['iceye:acquisition_range_sampling_rate']/len(rg)
    test=[]
    for i,j in ((0,0),(37,241),(778,505),(1764,795),(1024,512),(1211,146),(2047,1023)):
        a=np.exp((-2j*np.pi*az[i]/(df*len(az)))*np.arange(len(az)))
        b=np.exp((-2j*np.pi*rg[j]/(dk*len(rg)))*np.arange(len(rg)))
        direct=np.einsum('i,ij,j->',a,field,b,optimize=True)
        test.append(abs(val[i,j]-direct)/np.sqrt(p.mean()))
    assert max(test)<1e-9
    selected=abs(az)<bw/4
    rows=[]
    for n in range(-10,10):
        sel=(rg>=50e6*n)&(rg<50e6*(n+1))
        v=np.median(p[:,sel],axis=1)
        smooth=np.convolve(np.pad(v,20,mode='reflect'),np.ones(41)/41,mode='valid')
        th=.01*np.median(smooth[selected])
        above=smooth>th
        i,j=np.flatnonzero(above)[[0,-1]]
        assert 0<i<j<len(az)-1
        rows.append(dict(center_Hz=int((n+.5)*50e6),n=int(sel.sum()),
                    lower_Hz=float(az[i]),upper_Hz=float(az[j]),width_Hz=float(az[j]-az[i]),
                    bins_inside=int(j-i+1),holes=int((~above[i:j+1]).sum()),threshold=float(th)))
    result=fit(rows,carrier,bw)
    width=result['width_Hz']
    return dict(offset=offset,pixel=where,span=rows,fit=result,
            direct=float(max(test)),passed=.5<=abs(width['slope'])<=1.5 and width['R2']>.8)

def conclude(rows):
    signs=[np.sign(a['fit']['width_Hz']['slope']) for a in rows]
    count=sum(a['passed'] for a in rows)
    return {'passed':count,'signs':list(map(int,signs)),'supports_model':bool(min(signs)==max(signs)!=0 and count>=5)}

def check(data):
    assert data['source']==stamp()
    assert [r['offset'] for r in data['tiles']]==OFFSETS
    for r in data['tiles']:
        assert len(r['span'])==20 and r['direct']<1.e-9
        fit0=fit(r['span'],data['carrier_Hz'],data['width_Hz'])
        for field,stats in fit0.items():
            for k,v in stats.items():assert np.isclose(v,r['fit'][field][k],atol=1.e-9,rtol=1.e-11)
        w=fit0['width_Hz']
        assert r['passed']==(.5<=abs(w['slope'])<=1.5 and w['R2']>.8)
        print(r['offset'],round(w['slope'],4),round(w['R2'],6),
              round(w['intercept_Hz'],1),sum(b['holes'] for b in r['span']))
    assert conclude(data['tiles'])==data['conclusion']
    print(data['conclusion'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--iceye',type=Path)
    p.add_argument('--record',type=Path,required=True)
    args=p.parse_args()
    if args.iceye:
        sc=x50.scene(args.iceye,True)
        try:
            table=[report(sc,k) for k in OFFSETS]
            result=dict(source=stamp(),carrier_Hz=sc.properties['sar:center_frequency'],
                    width_Hz=sc.properties['iceye:processing_bandwidth_azimuth'],tiles=table,conclusion=conclude(table))
        finally:sc.f.close()
        with args.record.open('x') as h:json.dump(result,h,indent=1,allow_nan=False);h.write('\n')
    check(json.loads(args.record.read_bytes()))
    print(digest(args.record))
