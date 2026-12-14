"""One fixed optical alternative for all 23 positions. Post-reveal sensitivity only.
https://github.com/kravtsovd/giza-radar-check/issues/35#issuecomment-7688894816
Use the frozen table, the first field receipt, and the same field answers.
"""
from pathlib import Path
import csv,json,hashlib,argparse
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def parse(f):return json.loads(f.read_bytes())
def put(f,a):
    b=(json.dumps(a,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    if f.exists():assert f.read_bytes()==b
    else:f.write_bytes(b)
    return digest(f)
def run(a):
    assert digest(a.table)=='0413a880ac50022e092692599a30a52800014ae1962cf70f7b19cdc2c87c8493'
    where=a.output
    where.mkdir(exist_ok=True,parents=True)
    data=parse(a.targets)
    key=parse(a.key)
    assert key['target_file_sha256']==digest(a.targets)
    receipt=parse(Path(__file__).parent/'south_receipt.json')
    assert digest(a.targets)==receipt['targets.json'] and digest(a.key)==receipt['key.json']
    with a.table.open(newline='')as f:rows=list(csv.DictReader(f))
    assert len(data['targets'])==len(rows)==23
    # both maps use the very same historical mouth. Change neither the field order nor the membership when registering the alternate map.
    answers={}
    for v,r in zip(data['targets'],rows,strict=True):
        uid=v['id']
        s=key['answers'][uid]
        assert r['id']==s['id']==uid and s['object']==r['name']
        assert json.loads(r['blind_lon_lat'])==[v['lon'],v['lat']]
        assert s['structure_group']==v['building_group']
        v['lon'],v['lat']=json.loads(r['world_wall_refit_lon_lat'])
        answers[uid]={k:s[k]for k in ('id','depth_m','structure_group','object')}
    h=put(where/'targets.json',data)
    k=put(where/'reference.json',dict(context='Post-reveal wall alignment. Depths and groups are unchanged.',target_file_sha256=h,answers=answers))
    print(put(where/'registration.json',{'targets.json':h,'key.json':k}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['targets','key','table','output']:p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())

