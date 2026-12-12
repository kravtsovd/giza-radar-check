"""Ask whether ten adjacent Osiris X50 points can use the same segment.

The first test allows each point to choose its own window. Here the order
of spatial filtering and maximization over starts is reversed. A stricter
diagnostic enforces one start across the entire field. The historical
estimator, boxes and spatial pass criterion are imported without changes.
Source and provenance: precision_map.py DIRECT and publication issue 6.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import zipfile
import numpy as np
from scipy import ndimage
import focus
import precision_map as p


def synchronized(cube,n):
    # an even support width can create an alignment error. Check the opening with signed interval counts.
    assert cube.ndim==3 and np.min(cube)>=0
    mask=cube>0
    run=ndimage.binary_opening(mask,np.ones((n,1,1),bool))
    pref=np.zeros((len(cube)+1,*cube.shape[1:]),np.int16)
    np.cumsum(mask,axis=0,dtype=np.int16,out=pref[1:])
    first,depth,start=np.nonzero(pref[n:]-pref[:-n]==n)
    pref.fill(0)
    pref[first,depth,start]=1
    pref[first+n,depth,start]-=1
    assert np.array_equal(run,np.cumsum(pref[:-1],axis=0,dtype=np.int16)>0)
    return cube*run


def metrics(m):
    rows,summary=p.shifts(m)
    assert rows[101]==p.field(m,101)
    return dict(**rows[-1],translations=summary,levels=p.levels(m),
                anchor=dict(P135_13d25=float(m[135,24]),P143_13d25=float(m[143,24])))


def span(keys):
    if not keys:return []
    edges=np.flatnonzero(np.diff(keys)>1)+1
    return [[int(v[0]),int(v[-1])] for v in np.split(keys,edges)]


def compare(args,case,kind,archive,scale,expected):
    inputs,y,_=p.raw(args,kind,case)
    width=1300
    length=y.shape[1]
    starts=length-width+1
    assert (len(y),length,starts,len(p.DEPTH),p.DEPTH[24])==(149,1701,402,98,13.25)
    time=(np.arange(length)-(length-1)/2)*(2*np.pi*inputs['step_s']*.0807/.0807)
    cube=np.zeros((len(y),len(p.DEPTH),starts),np.float32)
    for i,signal in enumerate(y):
        phase=np.outer(p.DEPTH/scale[i],time)
        score,ratio=focus.fits(signal,phase,width)
        cube[i]=np.where((ratio>.30)&(score>0),score,0)
    base=cube.max(axis=-1)
    original=focus.support(base,10)
    check=metrics(original)
    source=p.from_archive(archive,kind,case,10)
    if source:
        filename,member,array=source
        contrast=p.contrast(array,focus.support(base[92:],10))
        assert contrast['changed_support']==0 and contrast['largest_absolute_difference']<1.e-6
        check['validation']=dict(file=filename,key=member,comparison=contrast)
    if expected and case=='raw':
        r=expected['cases'][case]['banks'][kind]
        assert r['input_sha256']==inputs['input_sha256']
        for k,v in check.items():
            if k not in ('validation','anchor'):
                assert json.loads(json.dumps(v))==r['gates']['10'][k],(case,kind,k)
    filtered=synchronized(cube,10)
    best=filtered.max(axis=-1)
    assert np.all(best<=original)
    shared=metrics(best)
    details=[p.field(filtered[:,:,j],101) for j in range(starts)]
    success=[j for j,t in enumerate(details) if t['passes']]
    hit=[j for j in success if details[j]['depth_m']==13.25]
    with_signal=[j for j,t in enumerate(details) if t['above_zero']]
    totals=[x['mass'] for x in details]
    most=int(np.argmax(totals))
    return dict(input_sha256=inputs['input_sha256'],independent=check,same_start_in_run=shared,
                independent_to_shared=p.contrast(original[101:],best[101:]),
                same_start_in_field=dict(segments=starts,passing_count=len(success),passing_intervals=span(success),
                   passes_at_13d25=len(hit),passing_at_13d25_intervals=span(hit),nonempty_count=len(with_signal),
                   fixed_start_200=details[200],max_mass_start=most,max_mass=details[most],
                   spectrum=[dict(label_m=float(z),count=sum(details[i]['depth_m']==z for i in success))
                             for z in sorted(set(details[i]['depth_m'] for i in success))]),
                anchors={str(i):span(np.flatnonzero(filtered[i,24]>0).tolist()) for i in (135,143)})


def main(a):
    p.x50.check(a.archive,p.PACKAGE)
    scale=p.geometry(a)
    expected=json.loads(a.reference.read_text())
    data=dict(source=p.DIRECT,archive_sha256=p.PACKAGE,code_sha256=p.record(Path(__file__)),
              independent_reference=p.record(a.reference),cases={},
              units='Reconstruction labels. Starts are inclusive, zero based, and overlapping. Tests use 10 adjacent points. See publication issue 6.')
    with zipfile.ZipFile(a.archive) as archive:
        for case in a.cases:
            rows=data['cases'][case]={}
            for kind in a.banks:
                r=rows[kind]=compare(a,case,kind,archive,scale,expected)
                t=r['same_start_in_run']
                v=r['same_start_in_field']
                print(case,kind,r['independent']['above_zero'],t['above_zero'],t['passes'],
                      t['depth_m'],t['translations']['passing'],v['passing_count'],v['passes_at_13d25'])
    with a.out.open('x') as f:
        f.write(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(p.record(a.out),a.out.name)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for opt in ['iceye','archive','coarse','fine','reference','out']:
        parser.add_argument('--'+opt,required=True,type=Path)
    parser.add_argument('--cases',nargs='+',choices=list(p.LABELS),default=['raw'])
    parser.add_argument('--banks',nargs='+',choices=list(p.BANKS),default=['G','F','A','B'])
    main(parser.parse_args())

