"""Read every azimuth pixel in 768 bridge rows to check the cropped-aperture approximation.
Public data from Umbra https://registry.opendata.aws/umbra-open-data/ (CC BY 4.0)
"""
from bridge_fetch import URL,SIZE,META,NR,NC,ROW,COL,sha,header,dump,read,Path,requests,np,argparse

START, HEIGHT, WIDTH=12800,768,35200
STEP=32


def sweep(folder):
    # an entire row is small compared with the single SICD. Never infer native bins from a thumbnail.
    old=read(folder/'bridge.json')
    assert old['metadata']==META and old['shape']==[NR,NC]
    assert old['hash']==sha((folder/'bridge.npy').read_bytes())
    chip=np.load(folder/'bridge.npy',allow_pickle=False,mmap_mode='r')
    dest=folder/'swath.raw'
    cache=folder/'swath.json'
    if cache.exists():
        receipt=read(cache)
        assert receipt['hash']==sha(dest.read_bytes()) and receipt['metadata']==META
        return receipt
    with requests.Session() as client:
        get,etag,xml,z,start=header(URL,SIZE,client)
        assert sha(xml)==META and z['first_segment_rows']>=START+HEIGHT and z['NumCols']==WIDTH
        assert start==old['first_byte'] and start+(START+HEIGHT)*WIDTH*8<SIZE
        ranges=[]
        for r in range(START,START+HEIGHT,STEP):
            lo=start+r*WIDTH*8
            hi=lo+STEP*WIDTH*8
            f=folder/f'row{r}.raw'
            if not f.exists():
                b,t=get(lo,hi)
                assert t==etag and len(b)==hi-lo
                part=f.with_suffix('.part')
                part.write_bytes(b)
                part.replace(f)
            b=f.read_bytes()
            block=np.frombuffer(b,dtype='>c8').reshape(STEP,WIDTH)
            assert np.isfinite(block).all()
            assert np.array_equal(block[:,COL:COL+NC],chip[r-ROW:r-ROW+STEP,:])
            ranges.append([lo,hi,sha(b)])
            print(r,len(ranges),ranges[-1][2][:12])
        with dest.open('wb') as s:
            for r in range(START,START+HEIGHT,STEP):
                f=folder/f'row{r}.raw'
                s.write(f.read_bytes())
        receipt=dict(url=URL,metadata=META,hash=sha(dest.read_bytes()),shape=[HEIGHT,WIDTH],
                     encoding='complex64 big-endian, C order',origin=[START,0],ranges_stop_exclusive=ranges)
        dump(cache,receipt)
        return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    print(sweep(p.parse_args().folder)['hash'])
