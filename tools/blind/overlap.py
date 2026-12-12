"""Count overlap of all 35 sampling positions, separately from label scoring.

The original locate.py keeps its preregistered checksum. Its geometric counts
refer to one center per entry. These are extensions, not new decision criteria.
This file reads only the signed anonymous field and acquisition geometry.
"""
import hashlib
import json
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
import locate as loc
from measure_blind import hashes

def counts(px,groups,prf):
    # A filtered azimuth row can depend on the entire source column.
    # Rectangle intersections alone underestimate the shared signal.
    n=px.shape[0]
    assert px.shape==(n,35,2)
    i,j=np.triu_indices(n,1)
    t=groups[i]!=groups[j]
    a,r=abs(px[i,:,None,:]-px[j,None,:,:]).transpose(3,0,1,2)
    select={'center':np.array([7]),'middle_five':np.arange(5,10),
            'central_line':np.arange(15),'reference_rows':np.arange(15,35),'all':np.arange(35)}
    q={}
    for name,ia in select.items():
        ib=ia
        u,v=a[:,ia,:][:,:,ib],r[:,ia,:][:,:,ib]
        out=q[name]={}
        for kind,when in [('identical_centers',(u==0)&(v==0)),
                         ('rect_24x32',(u<24)&(v<32)),
                         ('rect_128x128',(u<128)&(v<128)),
                         ('one_main_lobe_radius_and_32',(u<prf/850)&(v<32)),
                         ('any_az_and_128',v<128)]:
            k=when.any(axis=(1,2))
            graph=csr_matrix((np.ones(int(k.sum())),(i[k],j[k])),shape=(n,n))
            comps,labels=connected_components(graph,directed=False)
            out[kind]=dict(pairs_with_overlap=int(k.sum()),between_groups=int(t[k].sum()),
                           same_group=int((~t[k]).sum()),point_pairs=int(when.sum()),
                           tested_point_pairs=int(when.size),connected_sets=int(comps),
                           largest_set=int(np.bincount(labels).max()))
    return dict(target_pairs=len(t),different_groups=int(t.sum()),same_group=int((~t).sum()),
                azimuth_first_zero_px=float(prf/850),regions=q)

def audit(args):
    signed=hashes()['targets.json']
    loc.check(args.targets,signed)
    assert signed==loc.SENS['initial_targets_sha256']
    old=json.loads((args.work/'locations.json').read_text())
    assert old['targets_sha256']==signed
    rows=loc.inputs(args.targets)
    centers,_=loc.surface(args.heights,rows)
    xyz=loc.footprint(centers)
    labels=np.array([r['building_group'] for r in rows])
    assert old['groups']==labels.tolist()
    report=dict(protocol=loc.LOCK,targets=signed,code=loc.digest(loc.HERE/'overlap.py'),
                scope='Geometry only. Cross-record pairs. The carrier and core shift can alter footprints. Each bound is descriptive. Connected components do not estimate the number of independent observations.',
                scenes={})
    for dt in loc.DATES:
        # The acquisition checksums are verified in the measurement stage.
        with loc.scene(args.root,dt,verify=False) as scene:
            mapping=loc.mapping(scene,xyz)
        p=mapping['pts'].reshape(len(rows),35,2)
        orig=old['scenes'][dt]
        assert np.array_equal(p[:,7],orig['center_azimuth_range'])
        e=report['scenes'][dt]=counts(p,labels,orig['prf'])
        assert e['regions']['center']['rect_24x32']['pairs_with_overlap']==orig['pairs_overlapping_fine']
        assert e['regions']['center']['rect_128x128']['pairs_with_overlap']==orig['pairs_overlapping_128']
        print(dt,round(e['azimuth_first_zero_px'],1),[[v['pairs_with_overlap'],v['between_groups']] for v in e['regions']['all'].values()])
    loc.write(args.work/'overlap.json',report)

if __name__=='__main__':
    audit(loc.parser().parse_args())
