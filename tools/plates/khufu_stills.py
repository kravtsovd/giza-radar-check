"""Re-estimate the stair and connector geometry using the still figures only.
Figs 22,42,43 in https://www.mdpi.com/2072-4292/14/20/5231. Use the native rasters in
https://arxiv.org/src/2208.00811v1 under Figures. Do not resample the PDF panels.
The edge picks and camera fit were made without the rotation results.
"""
# intersect planes from the same drawn edge in independent camera poses.
import itertools,hashlib,json,sys
SHA={'22':'3bbf4be74e26754dc074be1e4d123fa9602fa8957273dd567dc82adaa3eea874',
     '42':'1474572d69d1acff7f94a19573c250b227cbf41b88e695c02ed706017a7146ba',
     '43':'d72ade1a45332d37edb0d2c57806336c635ebf1f8bfcdfab0141950cdaf55b50'}
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

S = 230.4
HEIGHT = 146.6
BASE = np.array([[0, 0, 0], [S, 0, 0], [S, S, 0], [0, S, 0], [S/2, S/2, HEIGHT]])

FILES = {
    '22': ('Fully_3D_2_1.jpeg', (857,844), {
        '01': [(490,1490),(1520,1100)], '30': [(59,917),(319,1455)],
        '23': [(38,816),(330,751)], '42': [(789,229),(903,459)],
        '43': [(85,751),(429,416)], '41': [(1009,392),(1580,939)],
        '40': [(481,1070),(685,298)], 
    }),
    '43': ('Tag_4_5_2.jpg', (920,930), {
        '23': [(209,1152),(1000,1710)], '30': [(1550,1210),(1124,1719)],
        '12': [(220,1081),(527,877)], '41': [(935,434),(911,591)],
        '42': [(270,1019),(822,511)], '40': [(1104,516),(1680,914)],
        '43': [(975,595),(1055,1500)],
    }),
    '42': ('Tag_4_5.jpg', (1180,920), {
        '01': [(2280,1186),(1600,1172)], '30': [(1140,1268),(1830,1228)],
        '23': [(53,1199),(903,1264)], '12': [(62,1188),(1030,1171)],
        '42': [(143,1082),(872,450)], '43': [(1129,327),(981,1190)],
        '41': [(1152,286),(1167,565)], '40': [(1300,350),(2050,980)],
    }),
    '39': ('Tag_1_4_7.jpg', (449,397), {
        '30': [(30,446),(845,454)], '23': [(30,444),(344,433)],
        '12': [(366,432),(641,432)], '42': [(372,396),(422,281)],
        '43': [(37,431),(273,259)], '40': [(535,112),(691,272)],
        '41': [(540,125),(700,291)], 
    }),
}

def cross_intersection(a,b):
    p = np.cross(a,b)
    return p[:2]/p[2]

def fit_line(rgb, ab, figure, label):
    a,b=np.array(ab, float)
    tangent=(b-a)/np.linalg.norm(b-a)
    normal=np.array([-tangent[1], tangent[0]])
    ref=a+np.outer(np.linspace(0,1,190),b-a)
    half_width=28 if figure in {'22','43'} else 15
    offsets=np.arange(-half_width,half_width+1)
    grids=(ref[:,None,:]+offsets[None,:,None]*normal).round().astype(int)
    data=rgb[grids[:,:,1],grids[:,:,0]]
    darkness=data.max(axis=2)<77
    if figure=='43' and label=='41':
        darkness=(data.max(axis=2)<135)&(np.ptp(data,axis=2)<30)
    estimates=[]
    for index,mask in enumerate(darkness):
        starts = np.flatnonzero(np.diff(np.r_[False,mask,False])>0)
        runs = np.split(starts,len(starts)//2) if len(starts) else []
        centers=[(sum(pair)/2-0.5-half_width,pair[1]-pair[0]) for pair in runs if pair[1]-pair[0]>2]
        if centers:
            mid,width=min(centers,key=lambda x:abs(x[0]))
            if abs(mid) < half_width-3:
                estimates.append((index, mid, width))
    if len(estimates)<30:
        raise ValueError((figure,label,len(estimates)))
    estimates=np.array(estimates)
    fit=least_squares(lambda q:(q[0]+q[1]*estimates[:,0]/189)-estimates[:,1],
                      [0,0],loss='soft_l1',f_scale=1)
    p1=a+normal*fit.x[0]
    p2=b+normal*(fit.x[0]+fit.x[1])
    q=np.cross(np.r_[p1,1],np.r_[p2,1])
    print('fit',figure,label,len(estimates), 'med residual',round(np.median(np.abs(fit.fun)),2),np.round(p1,1),np.round(p2,1))
    return q/np.linalg.norm(q[:2])

def homography(xy, uv):
    a=[]
    for (x,y),(u,v) in zip(xy,uv):
        a += [[x,y,1,0,0,0,-x*u,-y*u,-u],[0,0,0,x,y,1,-x*v,-y*v,-v]]
    return np.linalg.svd(a)[2][-1].reshape(3,3)

def pose_init(pts, center, f):
    h=homography(BASE[:4,:2],pts[:4])
    k=np.array([[f,0,center[0]],[0,f,center[1]],[0,0,1]])
    r1,r2,t=np.linalg.solve(k,h).T
    scale=np.sqrt(np.linalg.norm(r1)*np.linalg.norm(r2))*np.sign(t[2])
    r1,r2,t=[k/scale for k in (r1,r2,t)]
    m=np.array([r1,r2,np.cross(r1,r2)]).T
    u,s,v=np.linalg.svd(m)
    r=Rotation.from_matrix(u@v).as_rotvec()
    return np.r_[r,t,np.log(f),center]

def pmat(q):
    r=Rotation.from_rotvec(q[:3]).as_matrix()
    f=np.exp(q[6])
    k=np.array([[f,0,q[7]],[0,f,q[8]],[0,0,1]])
    return k@np.column_stack((r,q[3:6]))

def project(p, xyz):
    uv=np.column_stack((xyz,np.ones(len(xyz))))@p.T
    return uv[:,:2]/uv[:,2:3]

def camera(figure, fixed_center=False):
    filename,center,guesses=FILES[figure]
    path=Path(sys.argv[1])/filename
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA[figure]
    rgb=np.array(Image.open(path))
    lines={pair:fit_line(rgb,ab,figure,pair) for pair,ab in guesses.items()}
    pairs={
        '22': [('01','30'),('01','41'),('23','42'),('30','23')],
        '43': [('40','30'),('41','12'),('12','23'),('23','30')],
        '42': [('40','30'),('41','12'),('12','23'),('23','30')],
        '39': [('30','40'),('12','41'),('23','12'),('43','30')],
    }
    corners=[cross_intersection(lines[a],lines[b]) for a,b in pairs[figure]]
    apex_lines=np.array([lines[key] for key in lines if key.startswith('4')])
    apex=np.linalg.lstsq(apex_lines[:,:2],-apex_lines[:,2],rcond=None)[0]
    pts=np.vstack([corners,apex])
    print('observations', figure, np.round(pts,1))
    results=[]
    for f in (600,1100,1500,1900,2500,3200,4300):
        q0=pose_init(pts,center,f)
        if fixed_center:
            trial=least_squares(lambda q:(project(pmat(np.r_[q,center]),BASE)-pts).ravel(),
                                q0[:7], max_nfev=500)
            solution=np.r_[trial.x,center]
        else:
            trial=least_squares(lambda q:(project(pmat(q),BASE)-pts).ravel(),q0,max_nfev=500)
            solution=trial.x
        results.append((np.linalg.norm(trial.fun),solution))
    err,solution=min(results,key=lambda x:x[0])
    p=pmat(solution)
    print('camera',figure, 'fixed center', fixed_center, 'f and center:', np.round(np.r_[np.exp(solution[6]),solution[7:]],1),'RMS', round(err/np.sqrt(5),2),'fitted',np.round(project(p,BASE),1))
    return p,pts,float(err/np.sqrt(5))


tag3={
 '22': [(450,578),(490,571),(520,566),(550,560),(575,555),(770,518),(785,516),(810,511),(830,507),(850,503)],
 '42': [(660,780),(690,773),(710,769),(740,762),(820,742),(890,728),(915,722),(940,717),(985,707),(1005,703),(1115,678)],
 '43': [(580,834),(615,852),(650,871),(680,887),(710,903),(840,972),(865,985),(970,1040),(990,1051)],
}
east={
 '22': [(342,680),(350,710),(361,748),(387,850),(396,885),(405,920),(416,960),(423,990),(433,1020),(450,1085),(473,1150),(481,1200)],
 '42': [(1290,844),(1360,875),(1400,893),(1440,912),(1500,939),(1550,962),(1600,984),(1650,1007),(1700,1030),(1750,1053),(1780,1066),(1820,1084),(1840,1094),(1860,1101),(1900,1121),(1940,1139),(1980,1157)],
 '43': [(1075,1136),(1100,1127),(1120,1120),(1150,1108),(1180,1097),(1200,1089),(1225,1080),(1250,1070),(1280,1059),(1290,1055),(1320,1044),(1340,1036),(1400,1014),(1540,961)],
}
west={
 '22': [(1120,746),(1175,790),(1200,810),(1250,850),(1275,870),(1300,890),(1350,930)],
 '42': [(660,876),(700,900),(720,912),(740,923),(760,936),(780,948),(800,959),(820,972),(850,990),(870,1001),(895,1016)],
 '43': [(630,793),(705,754),(735,741),(760,728),(785,715),(810,702),(835,689),(860,675)],
}

def line_2d(points):
 a=np.array(points, float)
 center=a.mean(axis=0)
 normal=np.linalg.svd(a-center)[2][-1]
 return np.r_[normal,-normal@center], a

def line_3d(planes):
 normals=planes[:,:3]
 _,_,vt=np.linalg.svd(normals)
 direction=vt[-1]
 if direction[1]<0:
  direction=-direction
 foot=np.linalg.lstsq(normals,-planes[:,3],rcond=None)[0]
 angle=np.rad2deg(np.arctan2(direction[2],np.linalg.norm(direction[:2])))
 return foot, direction, angle


def intersect_y(p,uv,y):
 cam=np.linalg.solve(p[:,:3],-p[:,3])
 vec=np.linalg.solve(p[:,:3],np.r_[uv,1.])
 return cam+(y-cam[1])/vec[1]*vec
def columns(pts,p):
 a,q=line_2d(pts)
 b=a@p
 return b/np.linalg.norm(b[:3]),np.sqrt(np.mean((q@a[:2]+a[2])**2))
def record(fixed):
 figs=['22','42','43']
 raw={k:camera(k,fixed) for k in figs}
 output={}
 for name,marks in [('connector',tag3),('east',east),('west',west)]:
  obs={k:columns(marks[k],raw[k][0]) for k in figs}
  checks={}
  for group in list(itertools.combinations(figs,2))+[tuple(figs)]:
   v=np.array([obs[k][0] for k in group])
   # Intersect the infinite extension at x=S/2. Avoid claiming a unique point along an infinite line.
   foot,d,angle=line_3d(v)
   h=np.linalg.lstsq(v[:,1:3],-v[:,3]-.5*S*v[:,0],rcond=None)[0]
   q=np.r_[.5*S,h]
   es=np.linalg.svd(v[:,:3],compute_uv=False)
   row=dict(direction=d.tolist(),inclination_deg=float(angle),condition_normal_ratio=float(es[0]/es[1]))
   if name=='connector':
    bottom=[intersect_y(raw['22'][0],p,q[1]) for p in [(450.,628.),(520.,614.),(575.,604.),(777.,564.)]]
    row.update(upper_mid_m=q.tolist(),distance_residual_m=(v@np.r_[q,1]).tolist(),
              lower_from_22_m=[r.tolist() for r in bottom],lower_z_m=float(np.median([r[2] for r in bottom])))
   checks[','.join(group)]=row
  output[name]=dict(checks=checks,line_rms_px={k:float(obs[k][1]) for k in figs})
 output['calibration']={k:dict(P=raw[k][0].tolist(),xy=raw[k][1].tolist(),rms=raw[k][2]) for k in figs}
 return output
def main():
 out=dict(source='https://arxiv.org/src/2208.00811v1',sha=SHA,frame_m=[S,HEIGHT],
   origin='North base corner. Height above base. Compare sections 5.4 and 5.5 in the journal.',
   scope='Raster check. Shared drawing, separate point selection and camera solution. Lower edge assumes same depth on the north face. Short baselines are weak. Individual strokes of the staircase can be confused.',
   free=record(False),fixed=record(True))
 Path('khufu_stills.json').write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':main()
