from pathlib import Path
from datetime import datetime,timedelta
import json
import vesuvius_records as r
from orbit_screen import OUT as BASE
import hashlib

def requests_for(folder):
    for i,(ch,url) in enumerate(r.endpoints('2022-01-18','2022-01-19').items()):
        yield ch,url,folder/f'check18_{i}.mseed'
    file=BASE.with_name('orbit_edges.json')
    assert hashlib.sha256(file.read_bytes()).hexdigest()=='257f08bf8231e253d6dfd3c11567332bcbe79826d83a0930be8dc44512857f9f'
    q=json.loads(file.read_bytes())['tests'][-1]
    for it in q['options']:
        if not it['as_printed'] or it['shift'] not in [-3,2]:continue
        origin=datetime.fromisoformat(it['utc']).replace(microsecond=0,tzinfo=None)
        start=(origin-timedelta(seconds=95)).isoformat()
        end=(origin+timedelta(seconds=156)).isoformat()
        for i,ch in enumerate(r.CHANNELS):
            url=r.DATA.format(ch.split('.')[1],ch.split('.')[3],start,end)
            yield ch,url,folder/f'check{origin.day}_{i}.mseed'

if __name__=='__main__':
    import sys
    for ch,url,path in requests_for(Path(sys.argv[1])):
        r.fetch(url,path)
        print(path.name,path.stat().st_size,flush=True)
