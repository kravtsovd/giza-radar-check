"""Transfer a fixed ruler from the King's Chamber to the five relieving chambers.

https://github.com/kravtsovd/giza-radar-check/issues/14
Input profiles are sums of color indices, not exported pictures. The survey is
a reading from the scale of a published section, not from a point cloud.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import json
import itertools
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

D=Path(__file__).resolve().parent
OUT=D/'zed_test.json'
TABLE=D/'zed_sections.csv'
PROFILES=D/'zed_profiles.json'
SOURCES={
    'east_west':dict(url='https://pes.ff.cuni.cz/wp-content/uploads/sites/13/2026/11/PES_XXXVII_2026_web.pdf#page=106',
        sha256='1f778b34f9ff0671be88d378c60f3ee2465c658b463ae5d62c60c3ca968ca292',
        citation='Monnier, Laroze and Ciavatti (2026), page 104, Figure 8. Use pdfimages -f 106 -l 106 -j. Read the 5 m bar from x 741 to 1088. See zed_sections.py for each pick.',
        raster_sha256='2ee4d48bef804ab4c7e07f00d62756c2301a0640a33d19967b36d356aa2b4b95'),
    'height':dict(url='https://pdfs.petrieproject.com/cu31924012038927.pdf#page=134',
        sha256='bced464c57b8c34df491368113c076896c1e43d54d1b08ccb5fb7ccb5b3fbfeb',
        floor_in=1692.8,ceiling_in=[1921.6,1923.7],summary='Petrie, 1883. Use the finished floor and the mid-range underside of the ceiling.'),
    'ridge':dict(url='https://archive.org/download/operationscarrie02howa/operationscarrie02howa.pdf#page=164',
        sha256='f36ee925b393bdb8162f1ce81b9c393d04693972b4973e978f58fb3a0aad69ae',
        height_ft_in=[69,3],citation='Vyse II, 1840, page 112. The roof reference is interpreted as the inner ridge from the drawn section.'),
    'historic':dict(url='https://www.cheopspyramide.de/inhalt/dokumente/extern/maragioglio_piramidi_4tav.pdf#page=8',
        sha256='40daceb941ab6627c7a72061a579d0c490c1065a18ce5e91d7307a2e38263bf3',
        citation='Maragioglio and Rinaldi IV, plate 7, Figure 1, interior peak at 21.10 m. Historical cross-check only.'),
    'slides':['https://youtu.be/fVsOidEbDYI?t=92','https://youtu.be/fVsOidEbDYI?t=96']
}
FLOOR,CEILING,RIDGE=870,733,361
HEIGHT=5.838
COARSE=70
SCALES=[6,3,10,14]
TOL=.1


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def ruler(f=FLOOR,c=CEILING):
    py=(f-c)/HEIGHT
    h=(f-RIDGE)/py
    expected=(69*12+3)*.0254
    return dict(floor=f,ceiling=c,pixels_per_m=py,ridge_y=RIDGE,ridge_predicted_y=f-py*expected,
                recovered_m=h,reference_m=expected,error_m=h-expected,error_percent=100*(h/expected-1))


def bands(rows):
    gaps=np.array([[float(x['void_floor_z_m']),float(x['void_ceiling_z_m'])] for x in rows])
    assert gaps.shape==(5,2)
    slabs=np.column_stack([np.r_[HEIGHT,gaps[:-1,1]],gaps[:,0]])
    assert np.all(gaps[:,1]>gaps[:,0]) and np.all(slabs[:,1]>slabs[:,0])
    return np.stack([slabs,gaps],axis=0)


def extrema(y,axis):
    return [axis[find_peaks(s*y,prominence=1.)[0]] for s in (1,-1)]


def membership(z,peaks,tol,flip):
    result=[]
    for i in [0,1]:
        chosen=peaks[1-i if flip else i]
        found=[chosen[(chosen>=a-tol)&(chosen<=b+tol)].tolist() for a,b in z[i]]
        result.append(found)
    counts=[sum(bool(xs) for xs in block) for block in result]
    return dict(counts=counts,internal_dips=sum(bool(xs) for xs in result[1][:4]),
                full=bool(counts==[5,5]),positions=result)


def one(z,axis,p,floor=FLOOR,ceiling=CEILING,include=True):
    # neither the summit nor the gaps are used to estimate this transformation.
    pp=(floor-ceiling)/HEIGHT
    windows=floor-z[:,:,::-1]*pp
    peaks=extrema(p,axis)
    loose=membership(windows,peaks,TOL*pp,False)
    tight=membership(windows,peaks,0.,False)
    reversed_order=membership(windows,peaks,0.,True)
    if not include:
        return [tight['counts'],loose['counts'],reversed_order['counts']]
    return dict(row_limits=windows.round(3).tolist(),displayed=tight,margin=loose,opposite=reversed_order,
                opposite_margin=membership(windows,peaks,TOL*pp,True),extrema=[p[(p>=340)&(p<=750)].tolist() for p in peaks])


def contrasts(z,axis,profiles,dy):
    # All five courses receive equal weight, regardless of thickness. Integer samples whose centers lie inside a band contribute.
    windows=FLOOR-z[:,:,::-1]*((FLOOR-CEILING)/HEIGHT)
    first=np.ceil(windows[:,:,0]).astype(int)[:,:,None]+dy-axis[0]
    end=1+np.floor(windows[:,:,1]).astype(int)[:,:,None]+dy-axis[0]
    assert min(first.ravel())>=0 and end.max()<=len(axis) and np.all(end>first)
    sums=np.cumsum(np.pad(profiles,((0,0),(1,0))),axis=-1)
    means=(sums[:,end]-sums[:,first])/(end-first)
    return means[:,0]-means[:,1]


def ranked(scores,offsets):
    i=int(np.flatnonzero(offsets==0)[0])
    center=scores[i]
    tol=1.e-9
    j=int(scores.argmax())
    return dict(score=float(center),stronger=int((scores>center+tol).sum()),
                equal=int((abs(scores-center)<=tol).sum())-1,max_offset=int(offsets[j]),
                maximum=float(scores[j]),n_other=len(scores)-1,
                values=scores.round(6).tolist())


def assess(raw,data):
    x=np.array(raw['shifts'])
    ix=int(np.flatnonzero(x==0)[0])
    y=np.arange(raw['y0'],raw['y_stop'])
    w=np.diff(raw['strips'],axis=1).ravel()
    profiles=(np.array(raw['sums'])/w.sum())*(100/255)
    sides=(np.array(raw['sides'])/w[:,None])*(100/255)
    assert profiles.shape==(74,len(y))
    np.testing.assert_allclose(profiles[ix],np.average(sides,weights=w,axis=0))
    shifts=np.arange(-COARSE,COARSE+1)
    result={}
    for label,z in data.items():
        nominal=None
        per_scale=[]
        for s in SCALES:
            filtered=gaussian_filter1d(profiles,s,axis=-1)
            p=filtered[ix]
            details=one(z,y,p)
            if s==6:nominal=details
            tests=contrasts(z,y,filtered,shifts)
            score=tests.mean(axis=1)
            sides_here=gaussian_filter1d(sides,s,axis=-1)
            comparisons=[one(z,y,k,include=False) for k in sides_here]
            side_contrasts=contrasts(z,y,sides_here,shifts)
            corners=[]
            for f,c in itertools.product([-2,0,2],repeat=2):
                corners.append([f,c,one(z,y,p,FLOOR+f,CEILING+c,False)])
            per_scale.append(dict(sigma=s,extrema=details['extrema'],
                counts=one(z,y,p,include=False),sides=comparisons,ruler_motion=corners,
                stone_minus_void=tests[ix,:,COARSE].round(6).tolist(),
                side_stone_minus_void=side_contrasts[:,:,COARSE].round(6).tolist(),
                horizontal=ranked(score[:,COARSE],x),vertical=ranked(score[ix,:],shifts)))
        result[label]=dict(bands_m=z.tolist(),nominal=nominal,scale_changes=per_scale)
    return result


def run():
    assert digest(TABLE)=='fc53c13d67e0845f02a8f9b958f6602b7311aa440e2996f0f9109a8f2eec6d11'
    assert round((np.mean([1921.6,1923.7])-1692.8)*.0254,3)==HEIGHT
    with TABLE.open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==15 and 'east' in rows[0]['source'] and 'west' in rows[5]['source']
    cuts={k:bands(rows[i:i+5]) for i,k in [(0,'east'),(5,'west'),(10,'historical')]}
    raw=json.loads(PROFILES.read_text())
    result=assess(raw,cuts)
    summary={}
    for rule in ['displayed','margin','opposite','opposite_margin']:
        summary[rule]=all(result[k]['nominal'][rule]['full'] for k in ('east','west'))
    return dict(plan='https://github.com/kravtsovd/giza-radar-check/issues/14',
                profile_sha256=digest(PROFILES),survey_sha256=digest(TABLE),sources=SOURCES,
                labels=[r['name'] for r in rows[:5]],ruler=ruler(),cuts=result,fully_resolves_both=summary,
                definitions=dict(first='Five courses of stone below each cavity, lowest first.',
                     second='Five cavities, lowest first. The top of Campbell is the inner peak in the section.',
                     counts='Counts of bands containing at least one extremum, first for stone then void. List order is nominal, 0.10 m relaxation and reversed polarity.',
                     internal_dips='Count for the four internal openings. Under reversed polarity this counts peaks there.',
                     sides='First strip and second strip at the declared columns. Ruler motions are floor and ceiling offsets.',
                     contrast='Unweighted average of the five differences between mean stone and mean void. Scores are on a 0 to 100 display index.',
                     offsets='Horizontal controls run from -370 to 360 by 10. Vertical controls from -70 to 70 by one. Positive means right or down. Counts are descriptive.',
                     limits='The image was selected with the drawing visible. The profiles and shifts overlap. Testing the display cannot set a physical depth resolution.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    r=run()
    if a.check:assert json.loads(OUT.read_text())==r
    else:
        with OUT.open('x') as f:f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    for k,v in r['cuts'].items():
        j=v['scale_changes'][0]
        print(k,j['counts'],j['extrema'],round(j['vertical']['score'],3),[(g,j[g]['stronger'],j[g]['max_offset']) for g in ('vertical','horizontal')])
    print(r['fully_resolves_both'],digest(OUT))

