"""Estimate residual paired offsets on the *seen* windows only. No physical movement score."""
# these windows have already been measured and form a training set only. See issue 30.
import sys,json,time
from rotor_scale import *
from scipy.optimize import minimize
def run2(folder,batch,proof):
    batch.mkdir(parents=True,exist_ok=True)
    st,src=get(folder)
    st['step']=ALT
    sc=st['sc']
    z=makegrid(st,TEST)
    calib=[]
    for angle in (-.06,.06,0.):
        save=batch/('range-angle-'+str(angle)+'.npy')
        if not save.exists():
            raw,ref=raw_view(st,z,angle)
            np.save(save,raw)
        raw=np.load(save)
        for i,rc in enumerate(z['rc']):
            img=fft.fft2(sc.read(rc-np.array(SHAPE)//2,SHAPE),workers=1)
            read=angular_image(img,sc,angle,rc,AZ,LAG)
            y=raw[0,i]
            def f(a):
                return 1.-coh(y,read((a[0]*8.,a[1])))
            trial=minimize(f,[0.,0.],bounds=[(-6.,6.),(-6.,6.)],method='Nelder-Mead',options={'initial_simplex':np.array([[0.,0.],[.25,0.],[0.,.25]]),'xatol':1.e-5})
            assert trial.success
            delta=trial.x*[8.,1.]
            result=pair(y,read(delta))
            row=dict(point=rc.tolist(),angle=angle,i=i,est=delta.tolist(),after=result)
            calib.append(row)
            print(angle,i,*np.round(delta,3),round(result['coherence'],4),round(result['rho'],4),flush=True)
    (proof/'rotor_training.json').write_text(json.dumps(calib,default=clean,indent=1)+'\n')
if __name__=='__main__':run2(*(Path(k) for k in sys.argv[1:]))

