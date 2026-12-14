"""Compare the UTC interval in paired radar catalogue items, one asset at a time.
Source paths in data/evidence/shaker and item links in data/datasets.json.
https://registry.opendata.aws/capella_opendata/
"""
from pathlib import Path
from datetime import datetime
from urllib.request import urlopen
import argparse,hashlib,json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/'data'/'evidence'/'shaker'
BASE='https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-datetime/'
def sources():
    paths=lambda p:json.loads((ROOT/p).read_bytes())
    return ([v['header']['url'] for v in paths('motion_transfer.json')['tests']]
            +[paths('rotor_receipt.json')['source']]
            +[v['url'] for v in paths('buoy/sources.json')['dates'].values()])

# compare catalogue time intervals only when both records name one acquisition.
def get(key,filename,folder,alias):
    s=key.split('_')[-2][:8]
    prefix='/'.join('capella-open-data-'+z for z in [s[:4],s[:4]+'-'+s[4:6],s[:4]+'-'+s[4:6]+'-'+s[6:8]])
    url=BASE+prefix+'/'+key+'/'+key+'.json'
    if folder is None:
        with urlopen(url,timeout=25) as f:
            row=json.loads(f.read())
    else:
        obj=json.loads((folder/(alias+s+'.json')).read_bytes())
        assert obj['url']==url
        row=obj['data']
    p=row['properties']
    assert row['id']==key
    if alias:
        assert any(a['href'].endswith('/'+filename) for a in row['assets'].values())
    code=hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return dict(url=url,canonical_sha256=code,source_id=key,
                collect=p['capella:collect_id'],start=p['start_datetime'],end=p['end_datetime'],
                product=p['sar:product_type'],platform=p['platform'],mode=p['sar:instrument_mode'],
                centroid=p['proj:centroid'])

def build(folder):
    result=[]
    for url in sources():
        f=Path(url)
        actual=get(f.stem,f.name,folder,'actual-')
        ref=get(f.stem.replace('_SICD_','_SLC_').replace('_CPHD_','_SLC_'),None,folder,'')
        assert actual['collect']==ref['collect'] and ref['product']=='SLC'
        def difference(k):
            return (datetime.fromisoformat(ref[k])-datetime.fromisoformat(actual[k])).total_seconds()
        result.append(dict(measured_file=url,asset=actual,other=ref,
                           slc_start_minus_asset_s=difference('start'),
                           slc_end_minus_asset_s=difference('end')))
    assert len(result)==len({r['asset']['collect'] for r in result})==10
    return sorted(result,key=lambda r:r['asset']['start'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--saved',type=Path)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    r=build(args.saved)
    if args.out:
        args.out.write_text(json.dumps(r,indent=1)+'\n')
    else:
        assert r==json.loads((HERE/'pair_times.json').read_text()), 'Catalog metadata changed'
    print([(row['asset']['start'][:10],row['slc_start_minus_asset_s']) for row in r])
