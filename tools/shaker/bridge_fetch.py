"""Fetch only the bridge crop from the public Umbra-04 scene in Lotti et al., EVACES 2025, Table 1.

https://strathprints.strath.ac.uk/92689/1/Lotti-etal-EVACES-2025-Vibration-based-Structural-Health-Monitoring.pdf#page=6
https://registry.opendata.aws/umbra-open-data/ (CC BY 4.0)
"""
import argparse
from fetch import sha,header,dump,read,Path,requests,np

URL='https://umbra-open-data-catalog.s3.amazonaws.com/sar-data/task-data/d8c583dc-dc01-4543-b4e2-cc7f4f4ff414/2024-05-20-21-40-45_UMBRA-04/2024-05-20-21-40-45_UMBRA-04_SICD.nitf'
SIZE=7496237418
META='c172c49c03bb4a6e238e3205640a30eaa759f47e80cdafb1d8ee3c1f41d3bfb5'
ROW,COL=12670,15400
NR,NC=1280,4400

def collect(folder):
    # SICD contains one image segment. Check its exact XML and byte ranges before using a sample.
    folder.mkdir(exist_ok=True,parents=True)
    output=folder/'bridge.npy'
    receipt=folder/'bridge.json'
    if receipt.exists():
        old=read(receipt)
        assert old['url']==URL and old['metadata']==META and old['hash']==sha(output.read_bytes())
        return old
    with requests.Session() as s:
        get,etag,xml,z,start=header(URL,SIZE,s)
        assert sha(xml)==META and z['first_segment_rows']>=NR+ROW and start==1178
        label=folder/'sicd.xml'
        if label.exists():assert sha(label.read_bytes())==META
        else:label.write_bytes(xml)
        field=np.empty((NR,NC),dtype='<c8')
        width=z['NumCols']
        amount=0
        blocks=[]
        for r in range(0,NR,20):
            count=min(20,NR-r)
            a=start+8*((r+ROW)*width+COL)
            b=a+8*((count-1)*width+NC)
            piece=folder/f'tile-{r:04d}.npy'
            if piece.exists():
                assert (folder/f'tile-{r:04d}.sha256').read_text()==sha(piece.read_bytes())
                field[r:r+count]=np.load(piece,allow_pickle=False)
            else:
                buf,mark=get(a,b)
                assert mark==etag
                field[r:r+count]=np.ndarray((count,NC),dtype='>c8',buffer=buf,strides=(width*8,8))
                np.save(piece,field[r:r+count],allow_pickle=False)
                (folder/f'tile-{r:04d}.sha256').write_text(sha(piece.read_bytes()))
            blocks.append([a,b,sha(field[r:r+count].tobytes())])
            amount+=b-a
            if r%100==0:print(r,amount,flush=True)
        assert np.isfinite(field).all()
        np.save(output,field,allow_pickle=False)
        proof=dict(url=URL,bytes=SIZE,metadata=META,first_byte=start,source_bytes=amount,origin=[ROW,COL],shape=[NR,NC],
                  hash=sha(output.read_bytes()),ranges_stop_exclusive=blocks)
        dump(receipt,proof)
        return proof

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    d=p.parse_args().folder
    v=collect(d)
    print('collected',v['shape'],v['source_bytes'],v['hash'])
