"""Alternative readings of the field film. Test a schematic outline only.

Inputs are the three 1280 x 720 frames at the seconds in forepaw_direction,
the checked 2018 survey and Fig 28. No contact depths or core logs enter.
"""
from pathlib import Path
from itertools import product
import json
import hashlib
import argparse
import numpy as np
import forepaw_direction as d
import forepaw_overlap as o

FRAMES = {
    '63': '950c5e0421b48fc9a104d3f32d2b07be9d70efe50228b92087fa7d7907fc2633',
    '170':'dc5c433228666eadb18b865da09ed2fc21492b1aff1d734830719c44765de2af',
    '98': 'f31614bb4dcd326907fa60f228461ae44dca3e2fc04b4acf3923f2b3e61caeda',
}
REFIT = {'63': [[451.8,614.3],[661.2,355.2]], '170': [[527.5,561.4],[637.7,460.8]],
         '98': [[596.1,535.1],[735.5,390.6]]}
OUT=Path(__file__).resolve().with_name('forepaw_sensitivity.json')


def dark_fit(frame, seconds, half=7):
    # center a dark line on the marked tube. Width changes can include the neighboring support.
    from PIL import Image
    assert hashlib.sha256(frame.read_bytes()).hexdigest()==FRAMES[seconds]
    g = np.asarray(Image.open(frame).convert('L'),float)
    assert g.shape==(720,1280)
    p,q = np.array(d.SHOTS[seconds]['axis'],float)
    u = d.unit(q-p)
    across = np.array([-u[1],u[0]])
    pts = []
    for t in np.linspace(.1,.9,40):
        c = p + t*(q-p)
        dx = np.arange(-half,half+1)
        ij = np.rint(c+dx[:,None]*across).astype(int)
        pixels = g[ij[:,1],ij[:,0]]
        w = (pixels.max()-pixels)**2
        if w.sum():
            pts.append(c + across*(w@dx/w.sum()))
    center = np.mean(pts,axis=0)
    direction = np.linalg.svd(np.asarray(pts)-center,full_matrices=False)[2][0]
    if direction@u<0:
        direction = -direction
    end = direction*np.linalg.norm(q-p)/2
    return np.round([center-end,center+end],1).tolist()


def views():
    assert hashlib.sha256(d.SURVEY.read_bytes()).hexdigest()==d.CHECKSUM
    anchors=json.loads(d.SURVEY.read_bytes())['base_centers_ENU_m_from_candidate']
    k=np.asarray(anchors['Khafre'])+[0,0,136.4]
    u=np.asarray(anchors['Khufu'])+[0,0,138.5]
    f,r=d.first(k,u)
    hand={t:s['axis'] for t,s in d.SHOTS.items()}
    central={}
    stresses={}
    for name,axis in [('marked',hand),('refit',REFIT)]:
        n=d.normal(axis['63'],f,r,d.CENTER)
        for t in ['170','98']:
            m=d.normal(axis[t],f,d.later(k,f,t),d.CENTER)
            central[name+'_'+t]=d.bearing(n,m)[0]
        variants=[]
        for roll,fl,i,j in product((-3.,0.,3.), (750.,f,1100.,1350.), (-3.,0.,3.), (-3.,0.,3.)):
            n=d.normal(axis['63'],f,r,d.CENTER,i)
            m=d.normal(axis['170'],fl,d.later(k,fl,roll=roll),d.CENTER,j)
            variants.append(d.bearing(n,m)[0])
        stresses[name]=np.asarray(variants)
    return central,stresses


def evaluate(measurements,ties):
    out={}
    for tag in ('vertical','along_hole'):
        for length in (4.,5.,7.07,10.):
            # a sample distance follows the core, while the map label is usually vertical.
            if (tag=='vertical' and length>5.):
                continue
            depth=np.full(len(measurements),length)
            if tag=='along_hole':
                depth *= np.sin(np.radians(measurements[:,1]))
            rows = measurements.copy()
            rows[:,2:] *= depth[:,None]/5.
            p=np.concatenate([o.point_grid(t,rows) for t in ties])
            run={'vertical_m':[float(depth.min()),float(depth.max())],
                 'samples':len(p),'by_trace':{k:o.counts(o.test(p,k)) for k in o.TRACES}}
            if len(p)==1:
                run['west_north_m']=p[0].tolist()
            out[tag+'_'+str(length)]=run
    return out


def main(a):
    if a.frames:
        for stamp in REFIT:
            result=dark_fit(a.frames/('part-0-t'+stamp+'.png'),stamp)
            assert REFIT[stamp]==result,(stamp,result)
    survey=o.parse(a.survey,'survey')
    ties=[o.align(survey,t,i) for t in (-2.,0.,2.) for i in (19012,18998)]
    home=o.align(survey,0.,19012)
    c,v=views()
    points={k:dict(west_of_south_deg=float(b[0]),dip_deg=float(b[1]),
                   nominal_placement=evaluate(b[None,:],[home]),six_placements=evaluate(b[None,:],ties))
            for k,b in c.items()}
    result=dict(source=d.SOURCE,paper=o.PAPER,frames=FRAMES,refit_lines=REFIT,
                method='40 cross sections on the inner 80 percent. Fit a line through intensity deficit centers within seven pixels. Use squared deficits.',
                stress='Use shots 63 and 170. Vary both line tilts and later camera roll by -3, 0, +3 degrees. Later focal lengths are 750, first estimate, 1100 and 1350 pixels. Six placements as in forepaw_overlap.',
                limit='Counts describe finite geometry choices with shared inputs. The intervals along the hole are scenarios. No measured contact, length or location of a chamber follows.',
                units='Each triplet gives counts inside, outside and unreadable. Coordinates are local to the printed figure.',
                central=points,
                stress_with_six_ties={k:evaluate(b,ties) for k,b in v.items()},
                ranges={k:dict(west_of_south=[float(b[:,0].min()),float(b[:,0].max())],
                               dip=[float(b[:,1].min()),float(b[:,1].max())]) for k,b in v.items()})
    return d.rounded(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('survey')
    p.add_argument('--frames',type=Path)
    p.add_argument('--check',action='store_true')
    item=p.parse_args()
    result=main(item)
    if item.check:
        assert json.loads(OUT.read_bytes())==result
    else:
        with OUT.open('x') as f:
            f.write(json.dumps(result,allow_nan=False,indent=2)+'\n')
    for k,r in result['central'].items():
        print(k,r['west_of_south_deg'],r['dip_deg'],r['nominal_placement']['vertical_5.0']['by_trace'])
    for k,r in result['stress_with_six_ties'].items():
        print(k,r['vertical_5.0']['by_trace'],r['along_hole_5.0']['by_trace'])
    print(hashlib.sha256(OUT.read_bytes()).hexdigest())
