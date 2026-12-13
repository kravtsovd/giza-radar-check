"""Independent check of the stored two-second injection counts and selected raw pulses.
Inputs: work folder from pull.py, curve result, spread result, output path. See issue 28.
"""
# verify phase-direction ordering and rerank all 32 affected neighbors without harmonic compression.
from motion_io import *
from sound import FREQ
import sys
def stats(z):
 u=np.array(z['per_date_recovery_out_of_64'])
 b=np.array(z['static_count_out_of_8'])
 same=np.array(z['simultaneous_out_of_64'])
 assert np.min(u)>=0 and np.max(u)<=64 and np.min(b)>=0 and np.max(b)<=8
 assert not u[:,:,:,0,:].any() and np.all(same<=u[0]) and np.all(same<=u[1])
 for j,r in enumerate(z['summary']):
  frac=b[:,:,j,:].sum()/640.
  assert frac==r['false_rate']
  grid=[]
  for k,um in enumerate(z['excursions_um']):
   n=sum(int(u[0,f,j,k,i])*int(u[1,f,j,k,i]) for f in range(5) for i in range(8))
   a=n/(40*64**2)
   assert abs(a-r['independent'][k])<1.e-14
   assert abs(same[:,j,k,:].sum()/2560-r['synchronized'][k])<1.e-14
   grid.append(a)
  want=next((v for k,v in enumerate(z['excursions_um']) if min(grid[k:])>=.8 and frac<.025),None)
  assert r['cut_um']==want
 return dict(points=len(z['excursions_um'])*len(z['summary']),checks=[r['cut_um'] for r in z['summary']])
def direct(t,y,k,psf,hz,site):
 loc=33*site
 q=slice(loc,loc+33)
 unit=float(np.median(abs(y[:,loc])))
 starts=np.where(np.diff(np.floor(t/2.)))[0]+1
 edges=[0]+starts.tolist()
 if t[-1]-t[edges[-1]]<1.:edges.pop()
 mid=min(edges,key=lambda j:abs(t[j]-t[-1]*.5))
 edges.append(len(t))
 offsets=[0.]+[sign*h for h in (.2,.35,.50,.65,.8,1.,1.5,2.) for sign in (1.,-1.)]
 m=np.zeros((len(offsets),33))
 part=np.zeros((2,len(offsets),33,2),complex)
 for lo,hi in zip(edges,edges[1:]):
  time=t[lo:hi]
  a=np.sin(2*np.pi*hz*time+.37)
  h=psf[lo:hi,:,q].astype(complex)
  moving=(h[:,0]+a[:,None]*h[:,1]+a[:,None]**2*h[:,2])*np.exp(1j*k*.1*a[:,None])
  sig=y[lo:hi,q]+unit*moving
  for w,delta in enumerate(offsets):
   f=2*np.pi*(hz+delta)*time
   mat=np.column_stack([np.ones_like(f),np.cos(f),np.sin(f)])
   cf=np.linalg.lstsq(mat,sig,rcond=None)[0]
   m[w]+=(hi-lo)*abs(cf[0])**2
   part[int(lo>=mid),w]+=(hi-lo)*(np.conj(cf[0])*cf[1:]).T
 r=np.linalg.norm((part[0]+part[1]).imag,axis=2)/m
 sc=r[0]/np.median(r[1:],axis=0)
 v,u=part[:,0,0].imag
 return sc,float((u@v)/(np.linalg.norm(u)*np.linalg.norm(v)))
def run(work,curve,spill,out):
 first=read(curve);second=read(spill)
 co=dict(phase=stats(first),aperture=stats(second))
 report=[]
 for day,j,h in [(DAYS[0],0,0),(DAYS[0],2,2),(DAYS[1],0,0),(DAYS[1],4,2)]:
  t,y,k,src=data(work,day)
  z=np.load(work/'spread'/(day+'.npy'),allow_pickle=False,mmap_mode='r')
  hz=FREQ[j]
  scores,cs=direct(t,y,k,z,hz,h)
  ref=next(it for it in second['validation'] if it['day']==day and it['hz']==hz)['probe'][h]
  a=abs(scores[0]-ref['probe_target'])
  b=np.max(abs(scores[1:]-ref['probe_affected']))
  c=abs(cs-ref['probe_cos'])
  wins=int(np.sum(scores[0]>scores[1:]))
  assert wins==ref['probe_wins'] and max(a,b,c)<1.e-6
  report.append(dict(day=day,hz=hz,site=PLAN['sites'][h],rank_wins=wins,target_difference=a,neighbors_max=b,half_cos_error=c))
  print(day,hz,wins,a,b,c,flush=True)
 out.write_text(json.dumps(dict(files=[filehash(x) for x in [curve,spill]],statistics=co,day_checks=report),default=unpack,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))

