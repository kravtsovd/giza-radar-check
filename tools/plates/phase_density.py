"""Read the deterministic centerline of the proposed single-column example.
https://www.academia.edu/167376646/Boundary_induced_phase_locking_and_guided_helical_modes_in_SAR_Doppler_tomography_of_the_Giza_Plateau
Tables 1 and 9, section 9.1.3, Eqs. 36-45 and Fig. 7. Compare pitch_grid.py.
https://github.com/kravtsovd/giza-radar-check/issues/23#issuecomment-7691490728
"""
import argparse,json,math,os
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
SOURCE="https://www.academia.edu/167376646/Boundary_induced_phase_locking_and_guided_helical_modes_in_SAR_Doppler_tomography_of_the_Giza_Plateau"
PLAN="https://github.com/kravtsovd/giza-radar-check/issues/23#issuecomment-7691490728"
H=1200.
P=66.9
SIG=148.6
DIPS={'equations_37_39':H-676.3,'table_9':676.3}
RATIOS=[.81,.83,.85]

def density(z,c,r):
    return (1/P)/(1-(1-r)*np.exp(-.5*((z-c)/SIG)**2))

def integral(z,c,r):
    # integrating each Gaussian gives a grid-independent check on the discrete phase.
    out=z
    for n in range(1,24):
        d=math.sqrt(n/2)/SIG
        out+=(1-r)**n*math.sqrt(math.pi)/(2*d)*(math.erf((z-c)*d)+math.erf(c*d))
    return out/P

def spec(z,c,r,cycles):
    # Centerline W=1, noise term set to zero.  No taper or filtering unless stated.
    wave=np.cos(2*math.pi*cycles)
    pitch=len(z)*(z[1]-z[0])/np.arange(1,len(z)//2+1)
    rows={}
    for k,weight in [('flat',1),('Hann',np.hanning(len(z)))]:
        slope=np.dot(z-z.mean(),wave)/np.sum((z-z.mean())**2)
        q=(wave-wave.mean()-slope*(z-z.mean()))*weight
        b=abs(np.fft.rfft(q)[1:])**2
        order=np.argsort(-b)
        peak=order[0]
        fraction=b[peak]/b.sum()
        rows[k]=dict(top_bins=(1+order[:3]).tolist(),peak_pitch=float(pitch[peak]),
               peak_share=float(fraction),power18_over_peak=float(b[17]/b[peak]),
               power19_over_peak=float(b[18]/b[peak]),
               normalized_power_14_24=(b[13:24]/b.max()).tolist())
    return rows

def case(c,r):
    halves=[integral(600,c,r),integral(H,c,r)-integral(600,c,r)]
    ref=np.linspace(0,H,120001)
    u=density(ref,c,r)
    phi=np.r_[0,np.cumsum(.005*(u[1:]+u[:-1]))]
    assert abs(phi[-1]-sum(halves))<1e-9 and abs(phi[60000]-halves[0])<1e-9
    rows=[]
    for n in [*range(298,365),1200,4096]:
        z=np.linspace(0,H,n)
        y=[integral(float(x),c,r) for x in z]
        approx=density(z,c,r)
        yq=np.r_[0,np.cumsum(H/(n-1)*.5*(approx[1:]+approx[:-1]))]
        res=spec(z,c,r,np.array(y))
        check=spec(z,c,r,yq)
        assert all(res[t]['top_bins'][0]==check[t]['top_bins'][0] for t in res)
        rows.append(dict(N=n,**res,trapezoid_max_cycle_error=float(np.max(np.abs(y-yq)))))
    summarize={}
    for win in ['flat','Hann']:
        d=[v[win] for v in rows if v['N']<=364]
        summarize[win]=dict(peak_bins=sorted({v['top_bins'][0]for v in d}),
            pitch_range=[f(v['peak_pitch']for v in d)for f in (min,max)],
            ratio18_range=[f(v['power18_over_peak']for v in d)for f in (min,max)],
            peak_share_range=[f(v['peak_share']for v in d)for f in (min,max)])
    return dict(center=c,amin_over_a0=r,local_pitch_extrema_m=[P*r,1/min(float(u[0]),float(u[-1]))],
        turns_halves=halves,turns_total=sum(halves),mean_frequency_pitch_m=H/sum(halves),
        turns_above_baseline=sum(halves)-H/P,
        error_bound_analytic_turns=H/P*(1-r)**24/r,
        summary_298_364=summarize,examples=[v for v in rows if v['N'] in (298,320,364,1200,4096)],
        rows=[[v['N'],v['flat']['top_bins'][0],v['Hann']['top_bins'][0],v['trapezoid_max_cycle_error']]for v in rows])

def results():
    cases={name:[case(c,r)for r in RATIOS] for name,c in DIPS.items()}
    for a,b in zip(*cases.values()):
        assert np.allclose(a['turns_halves'],b['turns_halves'][::-1],rtol=0,atol=1e-12)
    control=case(DIPS['table_9'],1)
    return dict(source=SOURCE,plan=PLAN,
        scope='Deterministic centerline x=0 of the single-column example in section 9. Nominal coordinates from section 4.3. No raw measurement. The sweep through Fourier bins is an exploratory self-check in addition to the planned half-interval integral.',
        convention='z increases from 0 to 1200. Eq. 37 followed by Eq. 39 and Table 9 give opposite effective centers. Neither maps the signed coordinate to a known surveyed reference here. Swapping the axis reverses the order of halves.',
        method='Set nu=1. Inside the core use W=1 and eta=0. Integrate 1/(P*(1-(1-r)*exp(-.5*((z-c)/sigma)^2))) with the first 24 terms of a geometric series. Verify the turns by trapezoids with step 0.01. The grid FFT uses the real cosine with phi(0)=0. Subtract a fitted line, then use a flat window or a Hann window. Retain all positive bins including Nyquist. Compare the result to a trapezoid on the actual sample grid. Rows are N, flat peak bin, Hann peak bin, worst absolute trapezoid phase error in cycles.',
        limits='P is a baseline pitch. The strongest Fourier bin need not equal it. The analysis band, preprocessing and grid of the article are not fully specified. A restricted band, an offset phase, noise, a different observable or a different estimator may change the outcome. Neighbor bins are not necessarily separate physical modes. The nominal length scale is not validated by this calculation.',
        grid='298-364 endpoint-inclusive lengths reproduce the printed Table 1 pitches together with bins 18, 20 and 23 under the arithmetic of pitch_grid.py. Also check 1200 and 4096 samples. The control removes the confinement dip.',
        input=dict(H_m=H,P_m=P,sigma_m=SIG,k0_rad_per_m=2*math.pi/P,ratios=RATIOS,nu=1),
        no_modulation=control,variants=cases)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    out=json.dumps(results(),allow_nan=False,indent=1)+'\n'
    if args.out:args.out.write_text(out)
    else:print(out,end='')

