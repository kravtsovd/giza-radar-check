"""Choose the Trento 4 point by full-aperture intensity alone. Store the coordinates before measuring any motion."""
# an inaccurate catalog midpoint hid this acquisition. Use actual embedded timing.
from fetch import HERE, read, sha, dump, header, argparse, np, requests, Path

def select(d):
    d.mkdir(parents=True,exist_ok=True)
    for line in (HERE/'trento_lock.sha256').read_text().splitlines():
        h,f=line.split()
        assert sha((HERE/f).read_bytes())==h
    plan=read(HERE/'trento_plan.json')
    record=plan['before_selection']
    center=np.rint(plan['nominal_rc']).astype(int)
    with requests.Session() as s:
        get,tag,xml,z,offset=header(record['url'],record['bytes'],s)
        assert sha(xml)==record['xml_sha256']
        drdc=np.array([z['Grid/Row/SS'],z['Grid/Col/SS']])
        half=np.ceil(20/drdc).astype(int)
        lo=center-half
        size=2*half+1
        assert lo.min()>0 and lo[0]+size[0]<=z['first_segment_rows']
        path=d/'selection4.npy'
        if path.exists():
            chip=np.load(path,allow_pickle=False)
            assert np.array_equal(chip.shape,size)
        else:
            def scan(a):
                begin=offset+8*(a*z['NumCols']+lo[1])
                raw,etag=get(begin,begin+8*size[1])
                assert etag==tag
                return np.frombuffer(raw,dtype='>c8')
            chip=np.stack([scan(lo[0]+j) for j in range(size[0])])
            np.save(path,chip,allow_pickle=False)
    q=np.moveaxis(np.indices(size),0,-1)
    plane=(q-half)*drdc
    score=np.abs(chip)
    def strongest(origin_m,radius):
        ok=np.linalg.norm(plane-origin_m,axis=-1)<=radius
        assert np.any(ok)
        i=np.unravel_index(np.argmax(np.where(ok,score,-1)),score.shape)
        return dict(row_col=q[i]+lo,offset_m=plane[i],magnitude=float(score[i]),distance_from_predictor_m=np.linalg.norm(plane[i]-origin_m))
    best=strongest(np.zeros(2),20.)
    alt=(np.array(plan['reference_day_pixel'])-np.rint(plan['reference_day_rc']))*np.array([.1510745179006388,.0750113035942241])
    other=strongest(alt,2.)
    check=record | dict(candidate_row_col=best['row_col'],candidate_magnitude=best['magnitude'],prior_crop_origin=lo,
        prior_crop_shape=size,prior_chip_hash_be=sha(chip.astype('>c8').tobytes()))
    receipt=dict(test=4,sha256_plan=sha((HERE/'trento_plan.json').read_bytes()),selector_sha256=sha(Path(__file__).read_bytes()),
            input=check,spacing_row_col=drdc,selected=best,from_test5_offset_m=alt,neighbor=other,etag=tag)
    dump(d/'selection4.json',receipt)
    print('Test 4, main and secondary coordinates',best['row_col'],other['row_col'])
    print('receipt',sha((d/'selection4.json').read_bytes()))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    select(p.parse_args().folder)

