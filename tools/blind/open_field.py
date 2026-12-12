"""Transcribe only the prespecified field variable. No eligibility changes.
Forecast timestamp: https://github.com/kravtsovd/giza-radar-check/issues/1#issuecomment-7650047105
The first access in this trial took place after the public receipt.
"""
from pathlib import Path
import argparse
import json
import math
from evaluate import HERE,load,require,digest,locked

FIRST_FORECAST='939b37d4f0f86a4eb088eef92f2820a6f4845d5c417da40147c70a763d9fe088'
KEY='478900d0189bf5c70e6a6bdf4e4414ca89aef17d23f746646f8f14ff863dc8c9'
FIELD='e21249d590b802f46d206ad484d64ce73831302fcc6753aba3e9f61593f71ab6'
def transcribe(d,f,t):
    require(locked(d,'forecast.sha256')==FIRST_FORECAST,'Use the original forecast to reproduce the original score.')
    require(digest(f)==KEY and digest(t)==FIELD,'Wrong field files.')
    key=load(f)
    require(key['target_file_sha256']==FIELD,'Different version of the coordinates.')
    targets=sorted(load(t)['targets'],key=lambda r:r['id'])
    ids=[a['id'] for a in targets]
    require(ids==sorted(key['answers'])==[r['id'] for r in load(d/'forecast.json')['records']],'Different ids')
    rows=[]
    for t in targets:
        r=key['answers'][t['id']]
        require(t['building_group']==r['structure_group'],'Mismatched building')
        require(math.isfinite(r['depth_m']) and r['depth_m']>0,'Invalid depth')
        rows.append(dict(id=t['id'],depth_m=r['depth_m']))
    text=json.dumps(dict(sha256=KEY,records=rows),indent=2,allow_nan=False)+'\n'
    out=d/'references.json'
    require(not out.exists() or out.read_text()==text,'Reference file changed')
    if not out.exists():out.write_text(text)
    print(len(rows),digest(out))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--key',type=Path,required=True)
    ap.add_argument('--targets',type=Path,required=True)
    opt=ap.parse_args()
    transcribe(opt.work,opt.key,opt.targets)
