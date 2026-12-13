"""Instrument footprint of a point in the original pulse-grid model. See sound_curve_plan.txt.
Use the same Hann taper, translated band, sample indices and delay interpolation as pull.recover.
No synthetic replacement of the scenes. The additions are controls overlaid on observed samples.
"""
# a scatterer contributes to other traces, even when they are many image pixels away.
from sound_curve import *
from native import C,fft
import pull,argparse
A=.0002 # two-way delay expressed as length for 100 micrometers of peak displacement
def packet(state,half,bandwidth,sl):
 df=state['step']
 f=state['carrier']
 a,b=state['a'][sl],state['b'][sl]
 nr=state['grid_r'][:264]
 na=state['grid_a'][:264]
 delay=state['delta'][sl,None]+2.*(a[:,None]*na+b[:,None]*nr)
 off=np.rint((1./b-1.)*f/df).astype(int)
 n=fft.next_fast_len((2*half+1)*2)
 return dict(n=n,df=df,f=f,off=off,fc=f+off*df,delay=delay,r=nr,half=half,band=bandwidth)
def finite(x,N):
 # The arguments stay inside one unambiguous delay, centered near zero.
 tiny=abs(x)<1.e-10
 y=np.sin(np.pi*N*x)/np.sin(np.pi*np.where(tiny,1.,x))
 return np.where(tiny,N*(1.-(np.pi*x)**2*(N**2-1.)/6.),y)
def taper(x,N,q):
 return (2.*finite(x,N)+finite(x+q,N)+finite(x-q,N))
def fields(b):
 c0=np.repeat(CENTERS,33)
 n=b['n'];df=b['df'];d=b['delay']
 centers=d[:,c0]
 u=d*(n*df/C)
 r=np.floor(u).astype(int)
 frac=u-r
 wt=[-frac*(1-frac)*(2-frac)/6,(1+frac)*(1-frac)*(2-frac)/2,
     (1+frac)*frac*(2-frac)/2,-(1+frac)*frac*(1-frac)/6]
 theta=(2*np.pi/C)*((d-centers)*b['fc'][:,None]-2*b['f']*(b['r']-b['r'][c0]))
 phase=np.exp(1j*theta)
 N=2*b['half']-1;q=df/b['band']
 den=taper(np.array(0.),N,q)
 z=[]
 for sign in [-1.,0.,1.]:
  delta=sign*A
  h=(r/n)-((centers-delta)*(df/C))
  assert abs(h).max()<.1
  w=sum(v*taper(h+i/n,N,q) for i,v in zip([-1,0,1,2],wt))/den
  z.append(w*phase*np.exp((2j*np.pi/C)*delta*(b['fc']-b['f']))[:,None])
 # Remove the pure carrier sinusoid. The slow envelope and fractional carrier shift
 # have much less curvature. Reproduce them by interpolation at -A, 0, +A.
 x,y,z=z
 return np.stack([y,.5*(z-x),.5*(z+x)-y],axis=1)
def check_path(st,src,half,band,a,batch):
 # Independent direct insertion into the sampled RF grid, including all range bins used by the receiver.
 sel=np.arange(a,a+5)
 obs=src[st['ix'][sel]]
 mask=np.arange(-half,half+1)
 cols=st['width']//2+batch['off'][:,None]+mask[None,:]
 nf=batch['fc'][:,None]+batch['df']*mask
 d=np.array([0.,1.,-.87,.36,-.5])[:,None]*A
 fields0=fields(batch)
 checks=[]
 for i,center in enumerate(CENTERS):
  ref=batch['delay'][:,center,None]-d
  v=np.exp((-2j*np.pi/C)*(ref*nf-2.*st['carrier']*batch['r'][center]))/st['w'][sel,None]
  # The local PSF is before quantization and does not model saturation.
  y=np.zeros((len(sel),st['width'],2),dtype='f')
  y[np.arange(len(sel))[:,None],cols]=np.stack([v.real,v.imag],axis=-1)
  trace=pull.recover(obs,y,st,(a,a+5),half,band)[:,center:center+33]
  p=fields0[:,:,center:center+33]
  pred=(p[:,0]+d/A*(p[:,1]+d/A*p[:,2]))*np.exp((2j*np.pi/C)*d*st['carrier'])
  checks.append(float(np.max(abs(trace-pred))))
 return np.array(checks)
def prepare(args,day):
 work=args.work/'spread';work.mkdir(exist_ok=True)
 note,st,src,H=pull.start(args,day)
 band=note['bandwidth_hz']
 layout=json.loads((args.work/'pass'/day/'complete.json').read_bytes())['layout']
 assert note['geometry']==layout['geometry'] and band==layout['bandwidth_hz']
 count=note['valid']
 checks=[]
 for a in [0,count//2,count-6]:
  checks.append(check_path(st,src,H,band,a,packet(st,H,band,slice(a,a+5))))
 print(day,'point probe',np.max(checks),flush=True)
 assert np.max(checks)<1.e-5
 if args.probe:return
 target=work/(day+'.npy')
 y=np.lib.format.open_memmap(target,dtype=np.complex64,mode='w+',shape=(count,3,264))
 t0=time.monotonic()
 for lo in range(0,count,2048):
  sl=slice(lo,min(lo+2048,count))
  y[sl]=fields(packet(st,H,band,sl))
  if lo%32768==0:print(day,lo,count,round(time.monotonic()-t0,1),flush=True)
 y.flush()
 anchor=y[:,0,CENTERS]
 assert abs(anchor.imag).max()<1.e-5 and np.min(anchor.real)>.97
 power=np.mean(np.abs(y[:,0,:].reshape(-1,8,33))**2,axis=0)
 out=dict(day=day,script=filehash(Path(__file__)),source=filehash(args.work/'pass'/day/'complete.json'),array=filehash(target),
           center_gain_minmax=[anchor.real.min(),anchor.real.max()],mean_power_rel_unit=power,rf_probe_max_diff=checks,band_hz=band,
           count=count,span_max=A,validation_positions=[0,count//2,count-6],
           model='Single ideal phase center. Unit amplitude before delay interpolation and after application of AmpSF. No saturation, target extension, atmosphere or unknown topography.')
 (work/(day+'.json')).write_text(json.dumps(out,default=unpack,allow_nan=False)+'\n')
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 for name in ['work','root','raw']:parser.add_argument('--'+name,type=Path,required=True)
 parser.add_argument('--probe',action='store_true')
 args=parser.parse_args()
 for day in DAYS:prepare(args,day)

