"""Retrieve the open Hartelbrug II motion control in verified ranges.
Capella 72aaa515-51c3-4322-8c42-fa882321e4a5. See the linked asset below.
A full run needs 2.47 GB of free space. Default is the 8192-byte TIFF header.
"""
# tag and range checks guard against joining updates of a multipart product.
import json, hashlib, os, sys, time
from argparse import ArgumentParser
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'clock'))
from fetch import Reader
URL='https://capella-open-data.s3.us-west-2.amazonaws.com/data/2023/3/8/CAPELLA_C08_SP_SLC_HH_20230308212807_20230308212831/CAPELLA_C08_SP_SLC_HH_20230308212807_20230308212831.tif'
EXPECTED='"2854b9adf47b372abfed777d59eaa3b4-295"'
N=2467499868
FIRST=8192
CHUNK=8*1024**2

def check(p,full):
    t=time.time()
    tag=Reader(URL,None)
    tag.etag=EXPECTED
    tag.size=N
    folder=Path(p)
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/URL.split('/')[-1]
    part=path.with_suffix('.partial')
    receipt=folder/'rotor_image_chunks.json'
    if not part.exists() and not path.exists() and receipt.exists():raise ValueError('Existing receipt without data')
    if part.exists() and path.exists():raise ValueError('Conflicting copies')
    complete=path.exists()
    if complete:part=path
    logs=json.loads(receipt.read_bytes()) if receipt.exists() else []
    limit=N if full or complete else FIRST
    readmode='rb' if complete else 'ab+'
    with part.open(readmode) as f:
        f.seek(0,2)
        end=f.tell()
        if end>limit: raise ValueError('File already longer than requested download')
        if complete: assert end==N
        f.seek(0)
        cur=0
        allhash=hashlib.sha256()
        multipart=hashlib.md5()
        pending=b''
        checked=0
        for a,b,digest in logs:
            assert a==cur and 0<b-a<=8*CHUNK and b<=end
            data=f.read(b-a)
            assert len(data)==b-a and hashlib.sha256(data).hexdigest()==digest
            cur=b
            allhash.update(data)
            buf=pending+data
            for j in range(0,len(buf)-CHUNK+1,CHUNK):
                multipart.update(hashlib.md5(buf[j:j+CHUNK]).digest())
                checked+=1
            pending=buf[len(buf)//CHUNK*CHUNK:]
        if cur<end:
            raise ValueError('Unrecorded tail. Check the last reported byte range.')
        while cur<limit:
            size=min(FIRST-cur if cur<FIRST else 8*CHUNK,limit-cur)
            size=min(size,8*CHUNK)
            data=tag.block(cur,size)
            assert len(data)==size
            assert not complete
            f.write(data);f.flush();os.fsync(f.fileno())
            logs.append([cur,cur+len(data),hashlib.sha256(data).hexdigest()])
            cur+=len(data)
            tp=receipt.with_suffix('.tmp')
            tp.write_text(json.dumps(logs,indent=1)+'\n')
            tp.replace(receipt)
            allhash.update(data)
            buf=pending+data
            for j in range(0,len(buf)-CHUNK+1,CHUNK):
                multipart.update(hashlib.md5(buf[j:j+CHUNK]).digest())
                checked+=1
            pending=buf[len(buf)//CHUNK*CHUNK:]
            if len(logs)<=3 or len(logs)%10==0 or cur==limit:
                print(len(logs),cur,round(100*cur/limit,2),round(time.time()-t,1),flush=True)
    if cur==N:
        if pending:
            multipart.update(hashlib.md5(pending).digest())
            checked+=1
        computed='"'+multipart.hexdigest()+'-'+str(checked)+'"'
        assert computed==EXPECTED,computed
        if not complete:part.rename(path)
        obj=dict(source=URL,bytes=cur,sha256=allhash.hexdigest(),multipart_bytes=CHUNK,parts=checked,etag=computed)
        (folder/'rotor_image_receipt.json').write_text(json.dumps(obj,indent=1)+'\n')
    print('verified',cur,allhash.hexdigest())
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder')
    p.add_argument('--full',action='store_true')
    o=p.parse_args()
    check(o.folder,o.full)

