"""Stress tests on the scale comparison. See gotthard.py for exact source images.
After the primary comparison, check a broader search, a brightness fit, the effect
of column stripes, and how much of the marked public illustration the detail covers.
No geographical model is used.
"""
from gotthard import *
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter
SVD='https://github.com/Enoch72/SVD/blob/main/sar5.py'
SVD_SHA='fa345947010bd8c640449f38dab2924451b041b1'
ROME='https://www.youtube.com/watch?v=oXF4Y6q8bX0&t=3500s'

def global_search(a,b):
    # Fit grayscale on the whole image to give the shared-zoom alternative every chance.
    a0=cv.resize(luma(a),(655,272),interpolation=cv.INTER_AREA)
    cand=[]
    for f in np.arange(.065,1.001,.005):
        m,n=max(8,round(655*f)),max(8,round(272*f))
        sub=cv.resize(luma(b),(m,n),interpolation=cv.INTER_AREA)
        px,py=max(1,round(m*.025)),max(1,round(n*.025))
        score=cv.matchTemplate(a0,sub[py:-py,px:-px],cv.TM_CCOEFF_NORMED)
        j,i=np.unravel_index(np.argmax(score),score.shape)
        cand.append((float(score[j,i]),float(f),float((i-px)*a.shape[1]/655+f*AX),
                     float((j-py)*a.shape[0]/272+f*AY)))
    peaks=[]
    for score,f,mx,my in sorted(cand,reverse=True):
        if all(abs(f-x[1])>.025 or np.hypot(mx-x[2],my-x[3])>44 for x in peaks):
            peaks.append((score,f,mx,my))
        if len(peaks)==6:break
    return peaks

def optimise(a,b,start,shared):
    x,y,m,n=scoring_grid(393,164)
    keep=m|n
    gray=low(luma(a),1.6)
    q=cv.resize(luma(b),(393,164),interpolation=cv.INTER_AREA)
    def params(p):
        return [p[0],p[1],1/p[2],1/p[-1]]
    def residual(p):
        grid=maps(x,y,params(p))
        sampled=map_coordinates(gray,grid,order=1,mode='nearest')
        return -rho(q,sampled,keep)
    v=np.r_[start[:2],1/np.array(start[2:3] if shared else start[2:])]
    rad=[12.,12.]+[.010]*(len(v)-2)
    sol=minimize(residual,v,bounds=list(zip(v-rad,v+rad)),method='Powell',
                 options={'xtol':.000001,'ftol':.000004})
    p=params(sol.x)
    return (-residual(sol.x),p)

def gain_correct(img,radius=10):
    # The independent public method compares a column to adjacent columns of the full display.
    a=luma(img)
    avg=a.mean(0,dtype='d')
    g=np.pad(avg,radius,mode='reflect')
    ref=np.convolve(g,np.ones(2*radius+1),'valid')-avg
    return np.clip(a*ref[None,:]/(2*radius*(np.maximum(avg[None,:],1e-8))),0,255).astype('f')

def validate(a,b,fit):
    # Downsample the larger image into the smaller screenshot grid. Reverse the direction of prediction.
    mx,my,sx,sy=fit
    i=np.arange(int(np.ceil(mx-AX/sx+.03*W/sx)),int(mx-AX/sx+.97*W/sx))
    j=np.arange(int(np.ceil(my-AY/sy+.03*H/sy)),int(my-AY/sy+.97*H/sy))
    x,y=np.meshgrid(i,j)
    grid=[AY+(y-my)*sy,AX+(x-mx)*sx]
    keep=np.ones(x.shape,dtype=bool)
    def pair(l,r):
        q=l[y,x].astype('d')
        sample=map_coordinates(gaussian_filter(r.astype('f'),(sy*.42,sx*.42)),grid,order=1)
        def metrics(f):
            return dict(brightness=rho(f,sample,keep),texture=rho(band(f),band(sample),keep))
        return dict(raw=metrics(q),channels_centered=rho(q-q.mean(0),sample-sample.mean(0),keep),
                    detrended_texture=rho(band(q-q.mean(0)),band(sample-sample.mean(0)),keep),
                    top_bottom=[rho(band(q),band(sample),mask) for mask in [y<my,y>=my]])
    return dict(grid_shape=x.shape,untouched=pair(luma(a),luma(b)),neighbor_gains=pair(gain_correct(a),gain_correct(b)),
                note='Neighbor adjustment inspired by Sar Vertical Destriper, using float precision. Column means are per screenshot.')

def field(fit):
    mx,my,sx,sy=fit
    points=np.array([[720,392],[776,426],[800,471],[850,478],[902,540]])
    # The original arrow endpoints were read in the Rome frame, never used in fitting zoom.
    origin=np.array([0.,95.])
    scale=np.array([2619/1280,1086/530])
    pix=(points-origin+.5)*scale-.5
    dest=(pix-[mx,my])*[sx,sy]+[AX,AY]
    bounds=np.array([W,H])
    distance=np.minimum(dest+.5,bounds-.5-dest)
    stable=np.min(distance/(np.array([sx,sy])*scale),axis=1)
    q=[]
    for p,xy,r in zip(points,dest,stable):
        q.append(dict(arrow=p.tolist(),in_detail=bool(r>=0),detail_xy=xy.tolist(),
                      min_margin_source_video_px=float(r)))
    return q
if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('--test',type=Path,default=Path(__file__).with_name('gotthard.json'))
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    a,b=samples(args.folder,False)
    fit=json.loads(args.test.read_text())['observed']['independent']['fitted_overview_xy_zoom_xy']
    peaks=global_search(a,b)
    t=max(optimise(a,b,[xx,yy,1/f,1/f],True)for _,f,xx,yy in peaks)
    alt=optimise(a,b,fit,False)
    print(t,alt)
    data=dict(status='Exploratory after the two-axis fit.',sources=PUBLIC,control=SVD,
              blob=SVD_SHA,frame=ROME,illustration_size=[1280,720],illustration_crop_xywh=[0,95,1280,530],
              global_brightness_peaks=peaks,shared_brightness_fit=t,shared_brightness_test=report(a,b,t[1]),
              separate_brightness_fit=alt,separate_brightness_test=report(a,b,alt[1]),
              reverse_comparison=validate(a,b,fit),arrows=field(fit),
              displayed_diagonal_angle_after_zoom_deg=float(np.rad2deg(np.arctan(fit[3]/fit[2]))),
              warning='The diagonal angle is a scale example for a 45 degree mark. It does not assign a physical inclination to a line.')
    s=json.dumps(data,indent=2,allow_nan=False)
    if args.out:args.out.write_text(s+'\n')
    else:print(s)
