"""Compare one complete run with older working sets without exposing source images.
https://github.com/kravtsovd/giza-radar-check/issues/6
Run after all seven stages in sealed_run.py. The three comparison folders are optional.
"""
from pathlib import Path
from argparse import ArgumentParser
from collections import Counter
import hashlib,json,numpy as np


def checksum(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def changes(x,y,path,report):
    # keep metadata changes distinct from scores, rank and eligibility.
    if isinstance(x,dict):
        assert isinstance(y,dict) and not (x.keys()-y.keys())
        missing=set(y)-set(x)
        if missing:
            assert (path=='' and missing=={'options'}) or (
                path.endswith('/side') and missing in ({'defined','predictor'},{'defined','undefined_shifts','predictor'})),(path,missing)
            report['new_fields']+=sorted([path+'/'+z for z in missing])
        for k in x:changes(x[k],y[k],path+'/'+k,report)
    elif isinstance(x,list):
        assert isinstance(y,list) and len(x)==len(y)
        for i,(u,v) in enumerate(zip(x,y)):changes(u,v,path+'/'+str(i),report)
    elif type(x)!=type(y):
        assert path.endswith('/gap_Hz') and isinstance(x,float) and isinstance(y,int) and x==y
        report['numeric_type_changes']+=1
    elif x!=y:
        assert type(x) is float and abs(x-y)<1.e-12,(path,x,y)
        report['scalar_differences']+=1
        report['max_scalar_absolute']=max(report['max_scalar_absolute'],abs(x-y))


def verify(old,work,fresh):
    rows={}
    selected=sorted([name for name in fresh if (old/name).is_file()])
    for name in selected:
        p=old/name
        h=checksum(p)
        dest=work/name
        delta=dict(old_sha256=h,identical=h==fresh[name],new_fields=[],arrays={},compared_cells=0,compared_layers=0,
                   scalar_differences=0,max_scalar_absolute=0.,numeric_type_changes=0)
        rows[name]=delta
        if p.suffix=='.json':
            if not delta['identical']:changes(json.loads(p.read_bytes()),json.loads(dest.read_bytes()),'',delta)
        else:
            maps=name.startswith(('map_','view_'))
            if delta['identical'] and not maps:continue
            with np.load(p,allow_pickle=False) as left,np.load(dest,allow_pickle=False) as right:
                assert left.files==right.files
                for key in left.files:
                    x,y=left[key],right[key]
                    assert x.shape==y.shape
                    if key in ('qa','tracking'):
                        assert x.ndim==0 and x.dtype.kind==y.dtype.kind=='U'
                    else:
                        assert x.dtype==y.dtype
                    if maps and x.ndim==2:
                        assert np.array_equal(x,y) and np.isfinite(x).all()
                        delta['compared_cells']+=x.size
                        delta['compared_layers']+=1
                    if np.array_equal(x,y):continue
                    if key in ('tracking','qa'):
                        changes(json.loads(str(x)),json.loads(str(y)),'',delta)
                    else:
                        assert key in ('s','L') and not maps
                        m=abs(x-y).max()
                        r=m/abs(x).max()
                        assert r<1.e-12
                        delta['arrays'][key]=dict(norm_relative_max=float(r),absolute_max=float(m))
    total=lambda k:sum(d[k] for d in rows.values())
    return dict(shared=len(rows),identical=total('identical'),compared_layers=total('compared_layers'),
         compared_cells=total('compared_cells'),max_scalar=max(o['max_scalar_absolute'] for o in rows.values()),
         compared=rows)


def main(args):
    h=args.work/'receipt.json'
    data=json.loads(h.read_bytes())
    assert len(data['stages'])==7 and set(data['stages'])==set('controls shift sweep mask line conditions extended'.split())
    found={p.name:checksum(p) for p in sorted(args.work.iterdir()) if p.name not in ('receipt.lock','receipt.json')}
    assert found==data['files'] and len(found)==349
    out=dict(files=len(found),stages=data['stages'],scene=data['source']['scene'],raw_digests=data['source']['input_sha256'],
        suffix=Counter(Path(k).suffix for k in found),script=checksum(Path(__file__)),comparisons={},
        rule='Values in shared map arrays must agree exactly. Other numeric differences are allowed only as specified in this audit. Historical folders overlap and must never be summed as trials.')
    for key in ('legacy','partial','alternate'):
        old=getattr(args,key)
        if old is None:continue
        report=verify(old,args.work,found)
        out['comparisons'][key]=report
        print(key,*[report[v] for v in ('shared','identical','compared_layers','compared_cells','max_scalar')])
    args.out.write_text(json.dumps(out,sort_keys=True,indent=1,allow_nan=False)+'\n')
    print(checksum(args.out))


if __name__=='__main__':
    p=ArgumentParser()
    for k in ('out','work','legacy','partial','alternate'):p.add_argument('--'+k,type=Path,required=k in ('out','work'))
    main(p.parse_args())

