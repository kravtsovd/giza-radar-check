"""Compare embedded images in the two authors' PDFs. No page rendering.

Sources: https://arxiv.org/pdf/2208.00811#page=11 and
https://www.mdpi.com/2072-4292/14/20/5231/pdf#page=16
Pointer: https://www.accadradinuovo.com/Lab/giza_sar_verifica_en.html
section dated December 12, 2026. The equality of three rasters was
suggested there. Here the eligible pairs cover the entire figures inventory.
"""
from pathlib import Path
import argparse
import json
import hashlib
import pymupdf as pdf

PDFS=dict(preprint=('906b9c64e2537a24d8e473a9dbce00c2a866a8e4dd98d6e6042cd0575c53d35c',53),
          journal=('29d7be57ed9522e916ca347724f1f427e74a63a8eb349d8016dd384e7977c79d',59))

def image_hash(d,ref):
    raster=pdf.Pixmap(d,ref)
    return dict(channels=raster.n,pixels=hashlib.sha256(raster.samples_mv).hexdigest(),
                raw_stream=hashlib.sha256(d.xref_stream_raw(ref)).hexdigest())

def inventory(file,tag):
    with file.open('rb') as h:
        sha=hashlib.file_digest(h,'sha256').hexdigest()
    known,count=PDFS[tag]
    if sha!=known:
        raise ValueError('The PDF changed. Check the version and mapping for '+tag+'.')
    out=[]
    with pdf.open(file) as d:
        for page in d:
            if page.number==0:
                continue
            # In these versions, figure xrefs are ordered within each page.
            # Preprint page 12 lists its four figures out of display order.
            for row in sorted(page.get_images(),key=lambda item:item[0]):
                ref,mask,w,h=row[:4]
                if w<375 or h<160:
                    continue
                out.append(dict(figure=len(out)+1,page=page.number+1,xref=ref,
                          width=w,height=h,filter=row[8],**image_hash(d,ref),
                          mask=image_hash(d,mask)['pixels'] if mask else None))
    if len(out)!=count:raise ValueError('Unexpected number of figure objects')
    return dict(sha256=sha,count=count,figures=out)

def compare(p,j):
    matches=[]
    for a in p['figures']:
        for b in j['figures']:
            if (a['width'],a['height'],a['channels'],a['pixels'])!=(b['width'],b['height'],b['channels'],b['pixels']):
                continue
            matches.append(dict(preprint=a['figure'],journal=b['figure'],mask_also_identical=a['mask']==b['mask'],
                           stream_also_identical=a['raw_stream']==b['raw_stream'],pixels=a['width']*a['height']))
    return matches

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in [*PDFS,'out']:
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    p=inventory(args.preprint,'preprint')
    j=inventory(args.journal,'journal')
    matched=compare(p,j)
    scale=[dict(f_Hz=f,wavelength_m=6000/f,A_m=a,range_m=650000,
                resolution_m=6000/f*650000/(2*a)) for f in [12500,25000] for a in [42000,84000]]
    result=dict(preprint=p,journal=j,pymupdf=pdf.VersionBind,equal_pixels=matched,
        count_equal=len(matched),count_equal_masks=sum(x['mask_also_identical'] for x in matched),
        count_equal_streams=sum(x['stream_also_identical'] for x in matched),resolution=scale,
        explanation='A match requires equal dimensions, channels and every decoded raster byte. Alpha masks and compressed data have separate checks.',
        limits='This compares displayed figures, including annotations. It does not measure the true point response, or tell whether an intermediate volume changed.')
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(len(matched),'decoded matches,',[str(x['preprint'])+'='+str(x['journal']) for x in matched])
    print('mask',result['count_equal_masks'],'stream',result['count_equal_streams'])
if __name__=='__main__':
    main()

