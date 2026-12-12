"""An explicit family with the same wireframe error at different depths.

The calibrated variable is the known summit height. No field calibration
is assigned to the tomogram. Sources and reference pixel conventions are in
camera_plan.json and termini_ties.json.
"""
# the maximum residual can stay fixed while the summit moves inside its own residual disk.
from pathlib import Path
from math import hypot,sqrt
import json,hashlib

HERE=Path(__file__).resolve().parent

def project(m,x,y,z):
    v=[a*x+b*y+c*z+d for a,b,c,d in m]
    if v[2]<=0.:raise ArithmeticError('Behind camera')
    return v[0]/v[2],v[1]/v[2],v[2]

def check_vertices(m,ties):
    rc=[]
    for z,keys in enumerate(('base_vertices_left_back_right_front','lower_vertices_left_back_right_front')):
        for (x,y),(u,v) in zip([(0.,0.),(1.,0.),(1.,1.),(0.,1.)],ties[keys]):
            i,j,t=project(m,x,y,z)
            assert 0.025-1.e-8<=t<=5+1.e-8
            rc.append(hypot(i-u,j-v))
    return rc

def interval(camera,ties):
    # Summit coordinates are (a*D+b)/(c*D+d). D > 0 in metres.
    m=camera['camera_normalized']
    marks=check_vertices(m,ties)
    cap=max(marks)
    assert abs(cap-camera['maximum_px'])<1.e-6
    (ux,vx),(uy,vy),(uz,vz)=[(.5*(a+b)+d,-137*c) for a,b,c,d in m]
    ux-=700*uz
    uy-=92*uz
    vx-=700*vz
    vy-=92*vz
    A=ux**2+uy**2-(cap*uz)**2
    B=2*(ux*vx+uy*vy-cap**2*uz*vz)
    C=vx**2+vy**2-(cap*vz)**2
    assert A>0 and B**2>4*A*C
    rad=sqrt(B**2-4*A*C)
    lo,hi=(-B-rad)/(2*A),(-B+rad)/(2*A)
    assert 0<lo<648<hi
    vals=[]
    for depth in [lo,lo+.1,648.,hi-.1,hi]:
        u,v,t=project(m,.5,.5,-137/depth)
        value=hypot(u-700,v-92)
        assert value<=cap+1.e-7 and .025<=t<=5.
        if depth in [lo,hi]:assert abs(value-cap)<1.e-7
        vals.append(dict(depth=depth,summit=[u,v],denominator=t,error=value))
    return dict(allowance_px=cap,camera=m,vertex_errors=marks,coefficients=[A,B,C],depth_m=[lo,hi],checks=vals)

def main():
    path=HERE/'camera_results.json'
    data=json.loads(path.read_text())
    ties=json.loads((HERE/'termini_ties.json').read_text())
    for each in data['results'].values():
        for item in each.values():
            c=item['camera']
            if not c:continue
            marks=check_vertices(c['camera_normalized'],ties)
            u,v,den=project(c['camera_normalized'],.5,.5,-137/c['depth_m'])
            assert abs(max(marks+[hypot(u-700,v-92)])-c['maximum_px'])<1.e-7
            assert item['lower_bound']<=item['upper_bound']+.001
    results={key:interval(r['camera'],ties) for key,r in data['results']['648'].items()}
    for key,r in results.items():print(key,r['allowance_px'],r['depth_m'])
    out=dict(verified_camera_rows=sum(bool(r['camera']) for row in data['results'].values() for r in row.values()),
        inputs_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source='See camera_plan.json. This is a sensitivity test of a drawing.',
        construction='Select the camera fitted at 648 m. Divide its normalized third column by any proposed positive depth D when using the down coordinate in metres. The upper and lower square projections are unchanged. The predicted leader positions on the lower plane are unchanged. The metric projection is different. Only the known summit at -137 m moves in the drawing. Solve the quadratic inequality for its projected residual up to the largest error on any of the eight fixed vertices. At every depth between the roots the maximum vertex error stays exactly at that value. A positive denominator bounded at the two endpoints remains bounded throughout the interval.',
        limits='An interval gives examples, not a probability or an archaeological uncertainty range. It does not prove that all renderings are equally physical. Calibrated viewing geometry, a documented scale law or the original numerical arrays might remove the ambiguity. Only the inside version requires all eight ellipse interiors.',
        fits=results)
    (HERE/'camera_intervals.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')

if __name__=='__main__':main()
