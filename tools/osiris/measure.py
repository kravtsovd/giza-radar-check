"""Bounded single-process SLC measurement. No network calls."""
from __future__ import annotations
from x50 import Path, np, G, scene, prepare
import tracking
import argparse
import time

CASES = {'raw':{},'c1':{'offset':-2100},'c2':{'offset':-1300},'noise':{'mode':'noise'},
         **{key:{'mode':key} for key in ('cut_near','cut_far','phase_near','phase_far')},
         'endpoints':{'total':148.},'minus':{'slice_hz':-19750},'plus':{'slice_hz':19750}}

def measure(data,work,case_names,extras):
    sc = scene(data,verify=True)
    sc.f.close()
    work.mkdir(parents=True,exist_ok=True)
    for case in case_names:
        params = CASES[case]
        cache = work/(case+'.npz')
        if not cache.exists():
            print('prepare',case,flush=True)
            prepare(data,cache,verify=False,**params)
        widths = [('A',1772.85,1700,2)]
        if case in ('raw','c1','c2','noise','endpoints'):
            widths += [('B',1700.,1700,2)]
        if extras and case in ('raw','c1','c2','noise','minus','plus'):
            widths += [('Dec3',1772.85,3360,1),('Dec4',1772.85,3360,2)]
        for suffix,band,span,gap in widths:
            name = f'track_{case}_{suffix}'
            out = work/(name+'.npz')
            if out.exists():
                with np.load(out,allow_pickle=False) as f:
                    assert f['raw'].shape==(169,span+1-gap,5)
                continue
            start = time.monotonic()
            print('start',name,flush=True)
            tmp = work/(name+'.pending.npz')
            qa = tracking.run(cache,tmp,band,span,gap,validate=True)
            tmp.replace(out)
            print('finished',name,round(time.monotonic()-start,1),flush=True)

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iceye',type=Path,required=True,help='Directory with the X50 TIFF and JSON')
    parser.add_argument('--work',type=Path,required=True,help='Private local scratch space, outside the repository')
    parser.add_argument('--extras',action='store_true',help='Repeat December 3-4 comparisons')
    parser.add_argument('case',nargs='*',default=list(CASES))
    args = parser.parse_args()
    assert set(args.case)<=set(CASES)
    measure(args.iceye,args.work,args.case,args.extras)

