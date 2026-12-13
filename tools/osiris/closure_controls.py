"""How specific is 2 Hz offset addition? Inputs from sweep.py and remeasure.py.
Design https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7668945114
Run python closure_controls.py --fine FINE --coarse SWEEPS --out controls.json
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import closure as c

def score(folder,mode,case):
    # keep the selected positions, gain and weights even where no moving object was retained.
    short,long=[c.read(folder,mode,case,gap,pin=False) for gap in [2,88.57]]
    v=c.arithmetic(short,long,88.57,False)
    return v

def evaluate(fine,coarse):
    plan=c.digest(c.PLAN)
    assert plan==(c.HERE/'closure_plan.sha256').read_text().split()[0]
    results={}
    for key,folder in [('fine',fine),('sweep',coarse)]:
        for case in ['raw','c1','c2','noise']+(['cut_near','cut_far','phase_near','phase_far'] if key=='sweep' else []):
            s=score(folder,key,case)
            results.setdefault(key,{})[case]=s
            print(key,case,s['passes'],[[v['all']['passing'],v['T']['passing'],round(v['all']['median'],5),
                    [round(i['error'],4) for i in v['peaks']]] for v in (s['total'][n] for n in ['raw','after_reference'])])
    return dict(scene=c.S['scene'],closure_plan_sha256=plan,scope=c.S['limits'],centers=[-805,805],
                limits='One fixed randomization (x50.noise with seed 4), no new acquisitions. Edits are related tests on the same strip.',
                scrambled_passes_both=all(results[k]['noise']['passes'] for k in results),results=results)
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for f in ['fine','coarse','out']:p.add_argument('--'+f,type=Path,required=True)
    args=p.parse_args()
    v=evaluate(args.fine,args.coarse)
    args.out.write_text(json.dumps(c.clean(v),indent=1,allow_nan=False)+'\n')
    print(c.digest(args.out))
