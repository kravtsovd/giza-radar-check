"""Read the fixed selection of open Sentinel chips, without retaining temporary URLs.
Reference: https://planetarycomputer.microsoft.com/dataset/sentinel-1-rtc
Optical: https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a
Use inside an empty scratch directory next to a copy of the catalogue inputs.
Re-run to continue a partial read. A chip is accepted only by its SHA-256.
"""
# only anonymous provider links are inputs. A short-term read URL is never an output of the experiment.
import sys, json, logging, re, hashlib
from pathlib import Path
from functools import lru_cache
from urllib.parse import urlparse
from argparse import ArgumentParser
import requests
from hawara_swaths import sample

DATA=Path(__file__).resolve().parents[2]/'data'/'evidence'/'plates'
SOURCES={'sentinel1euwestrtc.blob.core.windows.net':'sentinel1-grd-rtc',
         'sentinel2l2a01.blob.core.windows.net':'sentinel2-l2'}
def load(p):
    return json.loads(Path(p).read_bytes())
@lru_cache(maxsize=2)
def access(host):
    base='https://planetarycomputer.microsoft.com/api/sas/v1/token/'
    path=host.split('.')[0]+'/'+SOURCES[host]
    resp=requests.get(base+path,timeout=25,allow_redirects=False)
    if resp.status_code!=200:
        raise RuntimeError('Anonymous read access unavailable')
    return resp.json()['token']
def public_read(scene,key):
    link=scene['assets'][key]['href']
    p=urlparse(link)
    if p.scheme!='https' or p.netloc not in SOURCES or p.query or p.fragment or not p.path.startswith('/'+SOURCES[p.netloc]+'/'):
        raise ValueError('Unexpected provider URL')
    return link+'?'+access(p.netloc)
def selection(which):
    if which=='optical':
        unique={}
        for d in load(DATA/'conditional.json')['days']:
            for r in d['sources']:
                k=(r['id'],r['band'])
                assert unique.setdefault(k,r)==r
        for r in unique.values():
            yield 'opt',r
    else:
        for b in ('vv','vh'):
            for r in load(DATA/(which+'_'+b+'.json'))['records']:
                yield 'rtc',r
def check(which):
    files={'transfer':['rtc2y.json'],'historic':['early'+str(y)+'.json' for y in range(2014,2019)],
           'optical':['sentinel-2-l2a.json']}[which]
    registry={x['id']:x for fn in files for x in load(fn)['features']}
    found=set()
    for folder,r in selection(which):
        ref=registry[r['id']]
        key=r['band']
        assert re.fullmatch('[A-Za-z0-9_]+',r['id']) and key in ('vv','vh','B02','B03','B04','B08')
        assert ref['properties']['datetime']==r['date'] and ref['assets'][key]['href']==r['source']
        assert (r['id'],key) not in found and '?' not in r['source']
        found.add((r['id'],key))
        yield folder,r,ref
    assert len(found)=={'transfer':204,'historic':543,'optical':12}[which]
def run():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('set',choices=['transfer','historic','optical'])
    cli.add_argument('--limit',type=int,help='Fetch only the first N of the requested set')
    cli.add_argument('--offline',action='store_true',help='Confirm the local chips and metadata only')
    a=cli.parse_args()
    # The data reader can otherwise emit provider addresses in diagnostics.
    logging.disable(logging.CRITICAL)
    jobs=list(check(a.set))
    if a.limit is not None and a.limit<=0:cli.error('Use a positive count')
    done=0
    for folder,r,s in jobs[:a.limit]:
        band=r['band']
        if a.offline:
            p=Path(folder)/(r['id']+'_'+band)
            saved=load(p.with_suffix('.json'))
            assert hashlib.sha256(p.with_suffix('.npy').read_bytes()).hexdigest()==r['sha256']
        else:
            saved=sample(s,band,folder,280,resolve=public_read)
            if saved is None:
                access.cache_clear()
                saved=sample(s,band,folder,280,resolve=public_read)
            if saved is None:
                sys.exit('Could not read '+r['id']+' '+band)
        assert all(saved[k]==r[k] for k in ('id','track','date','source','band','sha256')),r['id']
        done+=1
    print(a.set,done,'chip digests and identities verified')
if __name__=='__main__':run()

