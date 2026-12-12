"""Postfilter footprint on two distinct collections of published score maps."""
from pathlib import Path
from scipy.ndimage import binary_opening
from swap import sha, read, texture, json, np, argparse, HERE, LOCK, base64

PLAN,FILE=(HERE/'runs_plan.sha256').read_text().split()
assert sha(HERE/FILE)==PLAN
SRC=json.loads((HERE/FILE).read_text())
assert LOCK==SRC['khufu_plan']


def runs(a,p):
    # zero padding keeps separate depths from joining after flattening.
    edges=np.flatnonzero(np.diff(np.pad(a,((0,0),(1,1)),constant_values=False).ravel()))
    sizes=edges[1::2]-edges[::2]
    hist=np.bincount(sizes,minlength=21)
    kept=np.cumsum((hist*np.arange(len(hist)))[::-1])[::-1]
    assert kept[1]==a.sum()
    for t in [p,p+1]:
        mask=binary_opening(a,np.ones((1,t),bool))
        assert not (mask&~a).any() and kept[t]==mask.sum()
    return dict(minimum=int(min(sizes)) if sizes.size else None,
                maximum=int(max(sizes)) if sizes.size else None,
                runs=int(len(sizes)),at_p=int(hist[p]),in_exact_p=int(p*hist[p]),
                lost_at_p=int(a.sum()-kept[p]),
                lost_at_p_plus_1=int(a.sum()-kept[p+1]),
                counts_by_length=hist.tolist(),retained_1_to_20=kept[1:21].tolist())


def describe(key,t,p):
    horizontal=runs(t,p)
    vertical=runs(t.T,p)
    print(key,t.shape,int(t.sum()),horizontal['minimum'],vertical['minimum'],
          horizontal['at_p'],horizontal['lost_at_p'],vertical['lost_at_p'])
    return dict(line=key,label=p,shape_depth_by_position=list(t.shape),present=int(t.sum()),
                width_sufficient=t.shape[1]>=p,horizontal=horizontal,vertical=vertical)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('khufu',type=Path)
    parser.add_argument('yoshimura',type=Path)
    parser.add_argument('--out',type=Path,default=HERE/'runs_results.json')
    args=parser.parse_args()
    model=read(args.khufu)
    kh=[describe(c['id'],texture(c)[0][1]>0,2) for c in model['curtains']]
    raw=args.yoshimura
    assert sha(raw)==SRC['yoshimura_sha256']
    series=json.JSONDecoder().raw_decode(raw.read_text(encoding='utf-8').split('const DATA=')[-1])[0]['lines']
    assert len(series)==8
    check=[]
    for l in series:
        v=np.frombuffer(base64.b64decode(l['score_float32_base64'],validate=True),dtype='<f4')
        values=v.reshape(l['score_shape'])
        assert np.isfinite(values).all() and values.min()>=0.
        assert (values>0).sum()==l['positive_cells'] and values.shape[0]==l['positions']
        check.append(describe(l['name'],values.T>0,8))
    panel=[]
    for group in (kh,check):
        nonempty=[s for s in group if s['present']]
        summary=dict(P=group[0]['label'],all_lines=len(group),active=len(nonempty),
                     cells=sum(s['present'] for s in group),
                     lost_horizontal=sum(s['horizontal']['lost_at_p'] for s in group),
                     lost_vertical=sum(s['vertical']['lost_at_p'] for s in group),
                     exact_p_runs=sum(s['horizontal']['at_p'] for s in group),
                     active_with_length_p=sum(s['horizontal']['at_p']>0 for s in nonempty),
                     minimum=min(s['horizontal']['minimum'] for s in nonempty))
        panel.append(summary)
    result=dict(plan=PLAN,code=sha(Path(__file__)),decode=sha(HERE/'swap.py'),groups=panel,lines=kh+check)
    print(panel)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()

