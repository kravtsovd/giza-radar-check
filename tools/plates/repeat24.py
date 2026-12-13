"""Repeat the Figure 24 comparison using any of four checked ZIPs.
Read no executable content from those archives. See package24.json and the single note update below.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json, hashlib, csv, io, math
import zipfile
import numpy as np
from paired import HERE, digest, test, source, panels
from paired_outlines import check as outlines

def checked_package(file):
    # a revised note changed the container digest. Check each member before numerical input.
    expected=json.loads((HERE/'package24.json').read_text())
    # the December 13 revision changes only the note. Leave the earlier frozen manifest intact.
    expected['archives']['abcf90a7707b5466feec92b41b6d79915241c864528590aae74746bf1347c730']='7762795320455ffdfb680b4893314e206830383c3d8ed614f654d36d8c43e4d3'
    expected['archives']['8effe086b5bcc13fa42443be41430be321a285afcede815a9f0c0e6eadeb722d']='2bbe494055850d5622c9da49fd22654810cd4642fdf8d1f0209eb10271df4e71'
    rev=digest(file)
    if rev not in expected['archives']:
        raise ValueError('New revision. Audit member digests before use.')
    readers=['campo24','integrata','registro','poligoni','ritagli','trama','vani']
    with zipfile.ZipFile(file) as f:
        names=[z.filename for z in f.infolist() if not z.is_dir()]
        if len(names)!=len(set(names)):raise ValueError('Duplicate member')
        pins={**expected['identical'],'README_EN.md':expected['archives'][rev]}
        if {k:hashlib.sha256(f.read(k)).hexdigest() for k in names}!=pins:
            raise ValueError('Changed member')
        data={}
        for name in readers[:2]:
            with np.load(io.BytesIO(f.read(name+'.npz')),allow_pickle=False) as z:
                data[name]={k:z[k] for k in z.files}
            assert all(a.shape==(901,1009) for a in data[name].values())
        for name in readers[2:6]:
            data[name]=json.loads(f.read(name+'.json'))
        data['vani']=list(csv.DictReader(io.StringIO(f.read('vani.csv').decode())))
        return data

def verify(actual,previous):
    if isinstance(actual,dict):
        assert actual.keys()==previous.keys()
        for k in actual:verify(actual[k],previous[k])
    elif isinstance(actual,(list,tuple)):
        assert len(actual)==len(previous)
        for x,y in zip(actual,previous):verify(x,y)
    elif isinstance(actual,float):
        assert math.isclose(actual,previous,abs_tol=1e-7,rel_tol=1e-6),(actual,previous)
    else:assert actual==previous,(actual,previous)

def reproduce(package,journal):
    d=checked_package(package)
    result=test(panels(journal),d)
    places=outlines(d)
    for name,raw in [('paired_results',result),('paired_outlines_results',places)]:
        expected=json.loads((HERE/(name+'.json')).read_text())
        assert expected['plan']==source()[0]
        verify(raw,{k:v for k,v in expected.items() if k not in ['plan','script','source_reader','library']})
    for key in ('global-y','per_transition-y','global-x','per_transition-x'):
        y=result['factors']['independent-independent-'+key]['zero']
        print(key,y['lag'],round(y['minimum'],6))
    print('Matched both records including the cross-check, enlargements and 24 translations')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package',required=True,type=Path)
    p.add_argument('--journal',required=True,type=Path)
    a=p.parse_args()
    reproduce(a.package,a.journal)


