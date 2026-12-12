"""Independently associate the 24 stream matches with both printed captions.

Inputs and version hashes are listed in paired_plan.json and pdf_results.json.
"""
import json
import re
import csv
import argparse
from pathlib import Path
import pymupdf
from section import HERE, digest
from compare_pdfs import image_hash


def verify(p,rows):
    assert digest(p)==rows['sha256']
    found={}
    with pymupdf.open(p) as doc:
        for a in rows['figures']:
            page=doc[a['page']-1]
            assert image_hash(doc,a['xref'])=={k:a[k] for k in ('channels','pixels','raw_stream')}
            box=page.get_image_rects(a['xref'])
            assert len(box)==1
            labels=[(b[1],int(m[1])) for b in page.get_text('blocks')
                    if (m:=re.match(r'^Figure\s+(\d+)[.:]',b[4].strip()))]
            below=[(y-box[0].y1,k) for y,k in labels if y>=box[0].y1]
            if not below:continue
            gap,number=min(below)
            found[a['figure']]=(number,float(gap))
    return found


def main():
    ap=argparse.ArgumentParser()
    for k in ['preprint','journal','csv']:ap.add_argument('--'+k,required=True,type=Path)
    a=ap.parse_args()
    data=json.loads((HERE/'pdf_results.json').read_text())
    p,q=[data[k] for k in ('preprint','journal')]
    first,second=verify(a.preprint,p),verify(a.journal,q)
    identical=[]
    with pymupdf.open(a.preprint) as x,pymupdf.open(a.journal) as y:
        for u in p['figures']:
            for v in q['figures']:
                if u['raw_stream']!=v['raw_stream']:continue
                # verify bytes directly, and labels by physical position even if the object order changes.
                assert x.xref_stream_raw(u['xref'])==y.xref_stream_raw(v['xref'])
                for field in ('width','height','channels','pixels','mask'):
                    assert u[field]==v[field]
                i,j=u['figure'],v['figure']
                assert first[i][0]==i and second[j][0]==j and max(first[i][1],second[j][1])<20
                identical.append(dict(preprint_figure=i,journal_figure=j,preprint_page=u['page'],journal_page=v['page'],
                    preprint_xref=u['xref'],journal_xref=v['xref'],width=u['width'],height=u['height'],
                    raw_sha256=u['raw_stream'],pixels_sha256=u['pixels'],mask_sha256=u['mask'] or 'absent'))
    assert [(r['preprint_figure'],r['journal_figure']) for r in identical]==[(r['preprint'],r['journal']) for r in data['equal_pixels']]
    print(len(identical),'matched streams and printed labels')
    with a.csv.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(identical[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(identical)
    print('pairs',', '.join(f"{r['preprint_figure']}-{r['journal_figure']}" for r in identical))

if __name__=='__main__':
    main()

