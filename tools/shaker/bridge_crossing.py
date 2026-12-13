"""Read complete azimuth swaths for the eight public scenes. See issue 20.
https://github.com/kravtsovd/giza-radar-check/issues/20
"""
from bridge_passes import Path,ET,fetch_part,requests,np,read,dump,sha,argparse,getmeta,HOST
import hashlib

SOURCE=Path(__file__).with_name('bridge_crossing_sources.json')
INDEX=read(SOURCE)['scenes']
FOLDER='crossing'
# Static map footprint plus margins for all filters and off-deck checks. Absolute zero-based row start, length.
TILES={'172131':(3232,256),'202058':(13264,384),'202114':(12848,736),'202140':(12800,768),'202233':(12832,800)}


def digest(path,block=8388608):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(block),b''):
            h.update(b)
    return h.hexdigest()


def entry(d,key):
    folder=d/FOLDER/key
    cfg=read(folder/'scene.json')
    assert cfg['source']==INDEX[key]['source']
    assert cfg['sha256']==INDEX[key]['xml']==sha((folder/'sicd.xml').read_bytes())
    return folder,cfg


def load_raw(d,key):
    out,cfg=entry(d,key)
    y,m=TILES[key[:6]]
    n=cfg['metadata']['NumCols']
    location=out/'swath.raw' if key!='202140U04' else d/'swath.raw'
    rec=read(out/'extract.json')
    assert digest(location)==rec['sha256'] and location.stat().st_size==m*n*8
    assert rec['start']==y and rec['height']==m
    return cfg,np.memmap(location,dtype='>c8',mode='r',shape=(m,n)),y


def get(d,key,c):
    out=d/FOLDER/key
    if not (out/'scene.json').exists():
        out.parent.mkdir(exist_ok=True,parents=True)
        item=INDEX[key]
        assert item['source'].startswith(HOST)
        getmeta(c,dict(key=item['source'][len(HOST):],xml_sha=item['xml']),out)
    out,cfg=entry(d,key)
    y,m=TILES[key[:6]]
    n=cfg['metadata']['NumCols']
    base,length=cfg['segments'][0]
    assert n*(y+m)*8<=length
    mark=out/'extract.json'
    if mark.exists():
        load_raw(d,key)
        return read(mark)
    dest=out/'swath.raw'
    if key=='202140U04':
        dest=d/'swath.raw'
        assert sha(dest.read_bytes())==read(d/'swath.json')['hash']
    else:
        # only the stated bytes under one ETag may enter an observation.
        url=cfg['source']
        etag=None
        tmp=out/'transfer.bin'
        with tmp.open('wb') as f:
            for j in range(y,y+m,48):
                b,e=base+j*8*n,base+min(j+48,y+m)*8*n
                data,sz,tag=fetch_part(c,url,b,e)
                if etag is None:etag=tag
                assert etag and tag==etag and sz==cfg['length']
                f.write(data)
        assert tmp.stat().st_size==m*n*8
        tmp.replace(dest)
    a=dict(sha256=digest(dest),bytes=dest.stat().st_size,start=y,height=m,width=n,first=base+y*8*n,stop=base+(y+m)*8*n)
    dump(mark,a)
    return a


def run(d):
    items={}
    with requests.Session() as client:
        for key in INDEX:
            items[key]=get(d,key,client)
            print('read',key,items[key]['bytes'],items[key]['sha256'][:12],flush=True)
    dump(d/'bridge_swaths.json',items)
    print('total',sum(r['bytes'] for r in items.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    q=p.parse_args()
    run(q.folder)

