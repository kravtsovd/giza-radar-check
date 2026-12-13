"""Find the remapping without using the WAV header to select a knot count.
One block of Sound_1.wav at https://www.harmonicsar.com/HarmonicSAR/
Run python sound_grid.py Sound_1.wav. See sound_resize.py for recovery.
"""
# use code positions before assigning a physical clock to an audible tone.
from sound import pcm, Path, np, sys, json
from sound_resize import operator, ls
from scipy import signal

def comb(x,order):
 d=np.diff(x,n=order)**2
 window=np.hanning(len(d))
 amp=np.abs(np.fft.rfft((d-d.mean())*window,n=len(x)))/np.sum(d*window)
 # Report nonzero bins including slow changes in volume.
 best=np.argsort(-amp[1:])[:12]+1
 return dict(order=order,top=[int(i) for i in best],relative_amplitude=amp[best].tolist())

def locked(x,rate,knots):
 # The interpolation image is shifted and sometimes reversed.
 def analytic(edges):
  sos=signal.butter(8,edges,fs=rate,btype='bandpass',output='sos')
  return signal.hilbert(signal.sosfiltfilt(sos,x))
 w=np.hanning(len(x))
 t=np.arange(len(x))/rate
 spacing=knots*rate/len(x)
 rows=[]
 for lo,hi in [(8,22),(25,55),(33,45),(48,70)]:
  z=analytic([lo,hi])
  for h,sign in ((1,1),(2,-1),(2,1),(3,-1),(3,1),(4,-1)):
   edges=sorted(h*spacing+sign*np.array([lo,hi]))
   image=analytic(edges)
   product=image*(np.conj(z) if sign==1 else z)
   cross=np.sum(product*w*np.exp(-2j*np.pi*h*spacing*t))
   scale=np.sum(w*abs(z)**2)*np.sum(w*abs(image)**2)
   dt=np.fft.fftfreq(131072,1/rate)
   spectrum=np.abs(np.fft.fft(w*product,len(dt)))
   j=np.where((dt>h*(spacing-3))&(dt<h*(spacing+3)))[0]
   peak=j[np.argmax(spectrum[j])]
   rows.append(dict(band=[lo,hi],h=h,sign=sign,nominal=float(h*spacing),
    empirical_spacing=float(dt[peak]/h),peak_squared=float(spectrum[peak]**2/scale),
    nominal_squared=float(abs(cross)**2/scale),power_ratio=float(np.sum(w*abs(image)**2)/np.sum(w*abs(z)**2))))
 return rows
def local(x,n):
 rows=[]
 for size in (n-10,n-2,n-1,n,n+1,n+2,n+10):
  a=operator(size,len(x))
  z=a@ls(a,x)-x
  rows.append(dict(n=size,rms=float(np.sqrt(np.mean(z*z))),max_abs=float(np.max(abs(z)))))
 return rows
def run(p):
 fs,x,meta=pcm(p)
 results=[comb(x,d) for d in range(1,6)]
 n=results[1]['top'][0]
 profiles=[]
 for f in [x[:len(x)//2],x[len(x)//2:]]:
  d=np.diff(f,n=2)**2
  a=np.abs(np.fft.rfft((d-d.mean())*np.hanning(len(d)),n=len(x)))
  profiles.append([int(i) for i in np.argsort(-a[1:])[:6]+1])
 same=locked(x,fs,n)
 trial=local(x,n)
 print('Order and top indices',[(a['order'],a['top'][:3]) for a in results],profiles)
 print('RMS by knot count',[(r['n'],round(r['rms'],3)) for r in trial])
 print('Sideband squared at fixed spacing',np.round([r['nominal_squared'] for r in same if r['band']==[25,55]],3))
 out=dict(source=meta,differences=results,detected=n,halves_top_bins=profiles,
  implied_spacing_playback_hz=n*fs/len(x),comparisons=trial,images=same,
  scope='Diagnostic selected after inspection. A numerical transform is sufficient to explain the file. It does not date or calibrate the original observations.')
 Path('sound_grid.json').write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':run(Path(sys.argv[1]))

