"""Finite pulse and RF grid. Sources and scope:
https://github.com/kravtsovd/giza-radar-check/issues/7#issuecomment-7669386734
https://doi.org/10.1002/j.1538-7305.1960.tb03942.x
https://dlmf.nist.gov/10.12
https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.fresnel.html
https://github.com/capellaspace/jupyter-notebooks/blob/master/CPHD_by_Example.ipynb
Native negative-exponential Fourier convention. The positive displacement advances the return.
This conditional model starts after alignment of an isolated point.
"""
from time import monotonic
from scipy.special import fresnel,jv
from geographic_score import get_series
from timing import vectors
from chirp import (K,F,ALL,OFF,C,ROOT,Path,ArgumentParser,getscene,filehash,tree,CAP,
            PLAN,CENTERS,DAYS,read,np,unpack,json,hann,INJECT_PHASE,MODES,KINDS)
from pull import core,positions

SPEC=ROOT/'finite-plan.json'
assert filehash(SPEC)=='5aa7da96e8ba3e7755f09293c2b2780cdac85721790aeba53e73a33cbfb0b9ba'
assert filehash(ROOT/'chirp-plan.json')==read(SPEC)['prior']
METHODS=('flat','matched')
MOTION=.1
BETA=K*MOTION
ORD=np.arange(-6,7)
OFS=np.array([1,-1])
Z=2j*np.pi
SHAPE=(len(ALL),2,2)
HALF=2*len(ALL)
COLUMNS=2*HALF+1+2*len(F)*len(ORD)
GRIDSIZE=1025


def save(dest,table):
    part=dest.with_suffix('.partial')
    part.write_text(json.dumps(table,default=unpack,allow_nan=False,separators=(',',':'))+'\n')
    part.replace(dest)
    print(dest.name,filehash(dest),flush=True)


class Pulse:
    def __init__(self,args,day):
        self.day=day
        self.root=args.work
        self.name=name=CAP[DAYS.index(day)]
        r=tree(args.work,name)
        self.xml=r
        self.original=source=getscene(args.work,args.root,args.raw,day)
        source['sc'].f.close()
        self.step=source['step']
        self.scale=source['b']
        self.t=source['t']-source['t'][0]
        self.fc=source['carrier']
        self.f=self.fc+self.step*(np.arange(source['width'])-source['width']//2)
        self.grid=np.linspace(self.scale.min(),self.scale.max(),GRIDSIZE)
        meta=read(args.work/'bands'/day/'run.json')['setup']
        self.rf=np.array(meta['nominal_hz'])
        self.width=meta['bandwidth_each_hz']
        def val(s):return float(r.findtext('TxRcv/TxWFParameters/'+s))
        self.slope=val('LFMRate')
        self.T=val('PulseLength')
        assert self.slope>0 and abs(self.fc-val('FreqCenter'))<1.e-4
        assert abs(self.T*self.slope-val('RFBandwidth'))<1.
        assert abs(self.step*len(self.f)-self.T*self.slope)<1.
        _,ix,tx,rx,field=vectors(name,args.work)
        assert np.array_equal(ix,source['ix']) and np.array_equal(source['t'],.5*(tx+rx))
        layout=source['layout']
        self.extra=np.memmap(args.work/name/'pvp.bin','>f8','r').reshape((-1,layout['stride']//8))
        node=[el for el in r.findall('PVP/AddedPVP') if el.findtext('Name')=='RefTime']
        assert len(node)==1 and node[0].findtext('Format')=='F8'
        self.ref=self.extra[ix,int(node[0].findtext('Offset'))]-source['t']
        assert abs(self.ref).max()<1.e-9
        self.tx=field('TxPos','X=F8;Y=F8;Z=F8;')[ix]
        srp=field('SRPPos','X=F8;Y=F8;Z=F8;')[ix]
        self.carrierpath=np.linalg.norm(self.tx-srp,axis=1)
        cfg=read(args.work/'pass'/day/'complete.json')['layout']['geometry']
        geo=np.array(cfg['sites_lat_lon_hae']).reshape(-1,3)
        assert np.max(abs(positions().reshape(-1,3)-geo))<1.e-8
        self.xyz,_=core.ecef(geo)
        self.xyz=np.asarray(self.xyz,dtype=float)
        assert self.xyz.shape==(264,3)
        self.rows=ix

    def clock(self,index):
        # use the incident one-way reference clock, keeping every preexisting block boundary.
        delta=self.tx[index,None,:]-self.xyz[None,:,:]
        m=np.sqrt(np.einsum('ijk,ijk->ij',delta,delta))
        return self.ref[index,None]+(m-self.carrierpath[index,None])/C

    def window(self,scale,lane,subset=slice(None)):
        return hann((scale[:,None]*self.f[subset]-self.rf[lane])*(2/self.width))

    def product(self):
        p=self.original
        r=self.xml
        def pv(k):
            z=r.find('PVP/'+k)
            assert z.findtext('Format')=='F8'
            return self.extra[self.rows,int(z.findtext('Offset'))]
        a1,a2,fd=pv('aFRR1'),pv('aFRR2'),pv('aFDOP')*self.fc
        fs=float(r.findtext('TxRcv/RcvParameters/SampleRate'))
        rw=float(r.findtext('TxRcv/RcvParameters/WindowLength'))
        n=int(r.findtext('Data/Channel/NumSamples'))
        assert abs(fs*rw-n)<1.e-6 and abs(fs/self.step-1.2*n)<1.e-6
        signs=np.array([0,-1,1])
        filt=np.hanning(n)*np.exp((1j*np.pi/self.slope)*signs[:,None]*(self.f-self.fc)**2)
        raw=np.memmap(p['path'],'>i2','r',offset=p['off'],shape=(p['layout']['count'],n,2))
        # Repeat a pilot near the reference, then use distributed rows with no brightness selection.
        center=int(r.findtext('Channel/Parameters/RefVectorIndex'))
        near=center+np.arange(-4,4)
        ids=np.unique(np.r_[near,self.rows[np.rint(np.linspace(0,len(self.rows)-1,129)).astype(int)]])
        assert np.isin(ids,self.rows).all()
        cases=[]
        for j in ids:
            z=raw[j,:,0].astype(float)+1j*raw[j,:,1]
            y=abs(np.fft.ifft(z[None,:]*filt,axis=1))**2
            cases.append(dict(row=j,peak_fraction=y.max(axis=1)/y.sum(axis=1),bin=y.argmax(axis=1)))
        curve=np.array([o['peak_fraction'] for o in cases])
        dev=max(np.max(abs(a1/(2*self.fc/(C*self.slope))-1)),np.max(abs(a2/(2/(C*self.slope))-1)))
        return dict(day=self.day,input=p['note']['input'],xml=filehash(self.root/self.name/'source.xml'),
            pvp=filehash(self.root/self.name/'pvp.bin'),n_valid=len(self.rows),reference_vector=center,
            sign=int(r.findtext('Global/SGN')),T=self.T,center=self.fc,slope=self.slope,radio_step=self.step,
            tx_bandwidth_hz=self.T*self.slope,receive_samples=fs*rw,full_bins=fs/self.step,
            receive_seconds=rw,sample_rate_hz=fs,columns=n,slope_relative_disagreement=dev,
            doppler_hz=[min(fd),max(fd)],reference_minus_midpoint_s=[min(self.ref),max(self.ref)],
            quadratic_signs=signs,pilot_median=np.median(curve[np.isin(ids,near)],axis=0),
            median=np.median(curve,axis=0),zero_beats_both=np.sum(curve[:,0]>np.max(curve[:,1:],axis=1)),
            cases=cases)

    def edge(self,v):
        # scipy returns S first, then C. v is the baseband frequency.
        k=self.slope
        u=np.sqrt(2*k)*self.T/2
        x=np.sqrt(2/k)*v
        s,c=fresnel(u-x)
        t,b=fresnel(u+x)
        return (c+b)+1j*(s+t)

    def spec(self,f):
        v=f-self.fc
        return self.edge(v)*np.exp((-1j*np.pi/self.slope)*v**2)/np.sqrt(2*self.slope)

    def ratio(self,f,h):
        v=f-self.fc
        return self.edge(v-h)/self.edge(v)*np.exp((1j*np.pi/self.slope)*h*(2*v-h))

    def integral(self,f,h,theta,d):
        # Integrate on the transmitted support s, inverting s = u + d sin(theta + omega u).
        # The Jacobian includes the motion of both pulse edges.
        nodes,wt=np.polynomial.legendre.leggauss(12)
        size=16384
        s=(self.T/size)*(np.arange(size)[:,None]-(size-1)/2+nodes/2)
        angle=theta+2*np.pi*h*s
        for _ in range(4):angle=theta+2*np.pi*h*(s-d*np.sin(angle))
        phase=Z*(.5*self.slope*s**2-(f-self.fc)*s+f*d*np.sin(angle))
        return np.sum((self.T/(2*size))*wt*np.exp(phase)/(1+d*2*np.pi*h*np.cos(angle)))

    def control(self):
        phase=[.37,-.63]
        checks=[]
        for f in self.f[[0,17,len(self.f)//4,len(self.f)//2,len(self.f)*3//4,-2]]:
            base=self.integral(f,0.,0.,0.)
            for hz,theta in zip([12500.,40000.],phase):
                h=hz*ORD
                coef=self.ratio(f,h)*np.exp(1j*ORD*theta)
                pred=np.sum(coef*jv(ORD,(f-h)*BETA))
                truth=self.integral(f,hz,theta,2.e-3*MOTION/C)/base
                small=1.e-4
                fd=(self.integral(f,hz,theta,2.e-3*small/C)-self.integral(f,hz,theta,-2.e-3*small/C))/(2*small*base)
                lin=K*.5*(coef[7]*(f-hz)-coef[5]*(f+hz))
                checks.append(dict(f=f,hz=hz,theta=theta,static_error=abs(self.spec(f)/base-1),
                       harmonic_error=abs(pred-truth),derivative_error=abs(lin-fd)))
        p=self.spec(self.f)
        r=np.e*BETA*(self.f.max()/7+F.max())/2
        tail=2*self.T/min(abs(p))*r**7/(1-r)
        assert tail<1.e-9 and max(o['harmonic_error'] for o in checks)<1.e-8
        assert max(o['static_error'] for o in checks)<1.e-8 and max(o['derivative_error'] for o in checks)<1.e-6
        assert np.max(abs(self.ratio(self.f,0)-1))<1.e-12
        return dict(trials=checks,min_abs_P_s=min(abs(p)),max_abs_P_s=max(abs(p)),truncation_bound=tail)

    def coefficients(self):
        # separate the common RF response from the moving Hann support.
        # A delay perturbation differentiates at f - nF, not f. An amplitude variation has no such derivative.
        x=self.f[:,None]
        h=(ALL[:,None]*OFS).ravel()
        r=self.ratio(x,h)
        q=x-h
        vs=(F[:,None]*ORD).ravel()
        flat=jv(np.tile(ORD,len(F)),BETA*x)
        direct=jv(np.tile(ORD,len(F)),BETA*(x-vs))*self.ratio(x,vs)
        return np.hstack([K*q*r,K*self.fc*r,K*x,flat,direct])

    def table(self,coef,lane):
        from scipy.interpolate import CubicSpline
        ticks=monotonic()
        y=(self.f*self.grid[-1]>self.rf[lane]-.5*self.width)&(self.f*self.grid[0]<self.rf[lane]+.5*self.width)
        k=np.flatnonzero(y)
        assert k[0]>0 and k[-1]<len(self.f)-1
        sl=slice(k[0],k[-1]+1)
        input=np.ascontiguousarray(coef[sl]).view(np.float64)
        power=self.f[sl]*0+abs(self.spec(self.f[sl]))**2
        power/=power.mean()
        def evaluate(x):
            weights=self.window(x,lane,sl)
            w=np.vstack((weights,weights*power))
            w/=w.sum(axis=1)[:,None]
            from scipy.linalg.blas import dgemm
            assert np.isfinite(w).all() and np.isfinite(input).all() and np.min(w)>=0
            r=dgemm(1.,input.T,w.T).T.copy(order='C').view(np.complex128)
            if not np.isfinite(r).all():raise ArithmeticError('nonfinite window projection')
            # Independently recompute one full row in each real matrix product.
            control=np.einsum('i,ij->j',w[0],input).view(np.complex128)
            assert abs(r[0]-control).max()<1.e-12
            return r.reshape(2,len(x),COLUMNS)
        table=np.concatenate([evaluate(self.grid[j:j+128]) for j in range(0,len(self.grid),128)],axis=1)
        spot=np.linspace(0,len(self.t)-1,49).round().astype(int)
        b=self.scale[spot]
        goal=evaluate(b)
        spline=CubicSpline(self.grid,table,axis=1,extrapolate=False)
        interp=abs(spline(b)-goal).max()
        assert interp<2.e-7,interp
        out=dict(extremes=self.grid[[0,-1]],count=GRIDSIZE,lo=int(k[0]),hi=int(k[-1]),max_interpolation_error=interp)
        for h,method in enumerate(METHODS):
            side=table[h,:,:HALF].reshape(GRIDSIZE,-1,2)
            fixed=table[h,:,2*HALF,None,None]
            st=self.rf[lane]
            a,w=np.polynomial.legendre.leggauss(24)
            w*=(1.+np.cos(np.pi*a))/2
            w/=w.sum()
            base=np.zeros((GRIDSIZE,len(ALL)),complex)
            for m,v in enumerate(a):
                x=(st+v*self.width*.5)/self.grid[:,None]
                base+=K*w[m]*x*np.exp((Z/self.slope)*((x-self.fc)*ALL))
            ideal=np.stack((base,base.conj()),axis=-1)
            diff=abs(side/ideal-1.)
            pm=(side[:,:,0]+side[:,:,1].conj())*.5
            am=(side[:,:,0]-side[:,:,1].conj())*.5
            measures=dict(max_relative_complex=np.max(diff,axis=(0,2))[::len(OFF)],peak_all_offsets=np.max(diff),
                phase_response_max_relative=np.max(abs(pm/base-1.)),amplitude_leakage=np.max(abs(am/pm)),
                peak_phase_rad=np.max(abs(np.angle(side/ideal))),
                frozen_relative_error=np.max(abs(fixed[:,0,0]/(st*K/self.grid)-1)))
            out[method]=measures
        print(self.day,lane,'seconds',round(monotonic()-ticks,1),'spline error',interp,'peak',out['flat']['peak_all_offsets'],flush=True)
        return table,out

    def prepare(self):
        summary=dict(format=self.product(),checks=self.control())
        coef=self.coefficients()
        assert coef.shape==(len(self.f),COLUMNS)
        raw=[]
        for i,hz in enumerate(F):
            j=i*len(OFF)*2
            shifted=coef[:,j:j+2]
            ph=np.exp((Z/self.slope)*(self.f-self.fc)[:,None]*(hz*OFS))
            est=K*self.f[:,None]*ph
            diff=abs(shifted/est-1.)
            raw.append(dict(hz=hz,peak=diff.max(),central_95=diff[int(len(diff)*.025):int(len(diff)*.975)].max(),
                one_sided_m=np.abs(C*hz/(2*self.slope)),modulation_hz_peak=BETA*self.fc*hz,
                worst_asymmetry=np.max(abs(shifted[:,1]/shifted[:,0].conj()-1.))))
        summary['unaveraged']=raw
        tab=[]
        checks=[]
        for j in range(2):
            x,v=self.table(coef,j)
            tab.append(x)
            checks.append(v)
        summary['lanes']=checks
        data=np.stack(tab)
        assert np.isfinite(data).all()
        for k,m in enumerate(METHODS):
            d=data[:,k,:,:HALF].reshape(2,GRIDSIZE,len(ALL),2)
            pm=.5*(d[...,0]+d[...,1].conj())
            phase=np.angle(pm[1]/pm[0])[:,::len(OFF)]
            summary[m]=dict(hz=F,phase_min_degree=np.min(np.rad2deg(phase),axis=0),
                    phase_max_degree=np.max(np.rad2deg(phase),axis=0),max_absolute_gain=np.max(abs(pm[1])/abs(pm[0])),
                    delay_s=[float((phase/(2*np.pi*F)).min()),float((phase/(2*np.pi*F)).max())])
        summary['flat_vs_matched']=np.max(abs(data[:,0]-data[:,1]))
        return data,summary


def cache(w,day):return w/('finite_'+day+'.npy')


def prepare(args):
    info=dict(plan=filehash(SPEC),program=filehash(ROOT/'finite.py'),phases=ORD,rf_displacement_mm=MOTION,
        records={},remarks='The pilot checked eight lines around the reference vector. The wider check adds 129 evenly spaced valid rows per date, deduplicating any overlap. Coefficient arrays are generated intermediate data.')
    for day in DAYS:
        p=Pulse(args,day)
        array,info['records'][day]=p.prepare()
        np.save(cache(args.work,day),array,allow_pickle=False)
        info['records'][day]['cache_digest']=filehash(cache(args.work,day))
    save(args.work/'finite_pulse.json',info)


if __name__=='__main__':
    parser=ArgumentParser()
    for key in ['work','raw','root']:parser.add_argument('--'+key,type=Path,required=True)
    prepare(parser.parse_args())

