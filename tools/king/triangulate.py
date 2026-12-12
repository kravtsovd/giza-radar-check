"""Locate four printed intersections in the Nagoya data. Run on the original arXiv PDF."""
# each point is one sight-line pair. Views show the same data twice.
import argparse, json, hashlib, io
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from PIL import Image
import fitz

HERE = Path(__file__).resolve().parent
URL = "https://arxiv.org/pdf/1711.01576#page=3"
PDF = "9a1ebbbf17f3c372f43bba922dc711b79b40456d22281c09b4b2e2b8fa1b2559"
INCH = 0.0254
QZ = 834.4 * INCH
QN = (102.0 - 205.85) * INCH
GE = 287 * INCH

def runs(mask):
    return [sl[0] for sl in nd.find_objects(nd.label(mask)[0])]

def ends(mask):
    a,b = runs(mask)
    return np.array([(x.start+x.stop-1)*0.5 for x in (a,b)])

def coords(img, left, top):
    k = img < 100
    a,b = ends(k.sum(0)>700)
    c,d = ends(k.sum(1)>700)
    return (lambda x: left+(np.asarray(x)-a)*70/(b-a),
            lambda y: top-(np.asarray(y)-c)*70/(d-c),
            dict(x=[a,b],y=[c,d],left=left,top=top,width=70,height=70))

def cross_g(im):
    k = im < 100
    out = []
    for y,x in nd.find_objects(nd.label(k)[0]):
        if not (315<x.start<x.stop<780 and 200<y.start<y.stop<420): continue
        a = k[y,x]
        cx = x.start+np.where(a.sum(0)>=a.sum(0).max()-1)[0].mean()
        cy = y.start+np.where(a.sum(1)>=a.sum(1).max()-1)[0].mean()
        out.append([cx,cy,x.start,x.stop-1,y.start,y.stop-1])
    return sorted(out)

def cross_i(im):
    k = im[467:520,326:770] < 100
    out = []
    for sl in runs(k.sum(0)>8):
        yy = np.where(k[:,sl])[0] + 467
        out.append([326+(sl.start+sl.stop-1)*.5,yy.mean(),yy.min(),yy.max()])
    return sorted(out)

def cross_h(im):
    k = im[220:402,475:523] < 100
    out = []
    for sl in runs(k.sum(1)>=7):
        xx = np.where(k[sl])[1]+475
        out.append([xx.mean(),220+(sl.start+sl.stop-1)*.5,xx.min(),xx.max()])
    return sorted(out, key=lambda v:v[1])

def rooms(im, ng, zg):
    # A second datum check uses the gray wall strokes in g, with no registration to a radar image.
    mask = (im<235)&(im>145)
    q = mask[694:768,320:410]
    q_south,q_north = ends(q.sum(0)>39)+320
    q_floor = np.where(q.sum(1)>54)[0].mean()+694
    kc = mask[454:536,200:276]
    kc_south,kc_north = ends(kc.sum(0)>37)+200
    kc_roof,kc_floor = ends(kc.sum(1)>46)+454
    queen = [QN+ng(q_south), QN+ng(q_north), QZ+zg(q_floor)]
    king = [QN+ng(kc_south), QN+ng(kc_north), QZ+zg(kc_floor), QZ+zg(kc_roof)]
    residuals = [queen[0]-QN,queen[1]-102*INCH,queen[2]-QZ,
                 (king[0]+king[1])/2 + 11.01852, king[2]-43]
    assert np.max(np.abs(residuals))<.35
    return dict(queen_southN_northN_floorZ_m=queen,king_southN_northN_floorZ_roofZ_m=king,
        residuals_queen_south_north_floor_king_mid_floor_m=residuals,
        note="Read gray walls in panel g. The survey used the niche floor. The floor surface varies. King +43 is rounded.")

def evidence(src):
    assert hashlib.sha256(src.read_bytes()).hexdigest()==PDF
    with fitz.open(src) as doc:
        assert {135,136,137}<={r[0] for r in doc[2].get_images()}
        g,i,h = [np.asarray(Image.open(io.BytesIO(doc.extract_image(x)['image'])).convert('L')) for x in (135,136,137)]
    ng,zg,ag = coords(g,-20,60)
    ni,wi,ai = coords(i,-20,35)
    wh,zh,ah = coords(h,-35,60)
    first, second, third = cross_g(g), cross_i(i), cross_h(h)
    assert len(first)==len(second)==len(third)==4
    points=[]
    for p,q in zip(first,second):
        r = min(third,key=lambda arr:abs(zh(arr[1])-zg(p[1])))
        gn,gz = ng(p[0]),zg(p[1])
        In,Iw = ni(q[0]),wi(q[1])
        Hw,Hz = wh(r[0]),zh(r[1])
        err = np.array([Iw-Hw,gn-In,gz-Hz])
        assert np.max(np.abs(err))<.15
        enu = [GE-.5*(Iw+Hw),QN+.5*(gn+In),QZ+.5*(gz+Hz)]
        e = GE-wi(q[2:4])
        n = QN+ng(p[2:4])
        u = QZ+zg(p[4:6][::-1])
        points.append(dict(enu_m=enu,limits_from_printed_strokes_m=[e,n,u],delta_between_views_WNU_m=err,
            g_xy_and_x_y_bounds_px=p,i_xy_and_y_bounds_px=q,h_xy_and_x_bounds_px=r))
    assert len(set(p['h_xy_and_x_bounds_px'][1] for p in points))==4
    enu = np.array([p['enu_m'] for p in points])
    return dict(source=URL,sha256=PDF,plate="Morishima et al., 2017. Fig. 2g,h,i. Methods, triangulation.",
        survey="https://pdfs.petrieproject.com/cu31924012038927.pdf#page=105",
        survey_sha256="bced464c57b8c34df491368113c076896c1e43d54d1b08ccb5fb7ccb5b3fbfeb",
        origin="Petrie, printed pp. 66-67. Figure N=0 at south wall of Queen's Chamber, drawn Z=0 at the floor. W=0 at Gallery axis.",
        origin_E_N_U_m=[GE,QN,QZ],
        alternative_axis="Upper end at 284.4 inches east versus lower reference 287. This changes east by 0.066 m.",
        convention="Panel g gives north and height. Panel i gives north and west. Panel h gives west and height. Read each coordinate twice and average. Coordinates are local to the pyramid.",
        axes_g_i_h_px=[ag,ai,ah],room_check=rooms(g,ng,zg),points=points,
        centroid_enu_m=enu.mean(0),first_last_separation_m=np.linalg.norm(enu[-1]-enu[0]),
        projected_span_enu_m=np.ptp(enu,axis=0),
        worst_two_view_difference_m=np.abs([p['delta_between_views_WNU_m'] for p in points]).max(),
        caveats=["These centers refer to four angular bins. Their separation does not measure the length of an object.",
            "The plotted bars reflect angle bins. Their projections share sight lines. Treat bounds as descriptive and correlated.",
            "The mean is a fixed test location. An inclined feature or several gaps can shift the physical center.",
            "The axis conversion and figure pose add systematics. Agreement between views only tests reading of the drawing."])

if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('pdf',type=Path)
    ap.add_argument('--output',type=Path,default=HERE/'triangulation.json')
    args = ap.parse_args()
    d = evidence(args.pdf)
    args.output.write_text(json.dumps(d,indent=2,default=lambda a: a.tolist(),allow_nan=False)+'\n')
    print('ENU',np.round(d['centroid_enu_m'],3),'check (m)',round(d['worst_two_view_difference_m'],3))

