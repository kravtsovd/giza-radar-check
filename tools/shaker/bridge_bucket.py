"""Screen public keys for the second bridge acquisition and the neighbouring days.
Origin https://registry.opendata.aws/umbra-open-data/
No private asset link, signed query, or full bucket snapshot is saved.
"""
from pathlib import Path
from fetch import dump,sha
import datetime,requests,re,argparse
from collections import Counter
import xml.etree.ElementTree as ET
import time

HOST='https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/'
DATES=('2024-05-15','2024-05-16','2024-05-17','2024-05-20')
NAME=re.compile(r'(2024-05-(?:15|16|17|20)-\d{2}-\d{2}-\d{2}_UMBRA[-_]\d+)',re.I)


def check(folder):
    # dated STAC omits some public products. Positive and negative controls use identical listing rules.
    result={}
    with requests.Session() as client:
        for prefix in ('sar-data/','open-data/'):
            query={'list-type':2,'prefix':prefix}
            records={}
            other=[]
            total=0
            timed=0
            pages=[]
            while True:
                for attempt in range(5):
                    try:
                        x=client.get(HOST,params=query,timeout=30)
                        x.raise_for_status()
                        break
                    except requests.RequestException:
                        if attempt==4:raise RuntimeError('Public listing failed') from None
                        time.sleep(2**attempt)
                root=ET.fromstring(x.content)
                names=[r.findtext('{*}Key') for r in root.findall('{*}Contents')]
                assert len(names)==int(root.findtext('{*}KeyCount'))
                total+=len(names)
                pages.append(sha(('\n'.join(names)+'\n').encode()))
                for key in names:
                    if re.search(r'/20\d\d-\d\d-\d\d-',key):timed+=1
                    hit=NAME.search(key)
                    if hit:
                        item=records.setdefault(hit.group(1),dict(count=0,sicd=[],metadata=[]))
                        item['count']+=1
                        if key.lower().endswith('_sicd.nitf'):item['sicd'].append(key)
                        if key.lower().endswith('.json') and 'stac' in key.lower():item['metadata'].append(key)
                    elif any(day in key for day in DATES) or 'glasgow' in key.lower():
                        other.append(key)
                if len(pages)%25==0:print(prefix,len(pages),total,flush=True)
                if root.findtext('{*}IsTruncated')=='false':break
                query['continuation-token']=root.findtext('{*}NextContinuationToken')
                assert query['continuation-token']
            result[prefix]=dict(names=total,dated=timed,page_digests=pages,records=records,other=other)
            for day in DATES:
                found=sorted(a for a in records if day in a)
                print(day,len(found),[a for a in found if '20-21-' in a or '21-40-' in a],flush=True)
            dump(folder/'bridge_bucket.json',dict(root=HOST,observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),groups=result))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    q=p.parse_args()
    check(q.folder)

