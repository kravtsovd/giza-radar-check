"""Read the first visible H/V peak and cross-check equations in the 2026 field paper."""
import argparse
import json
import numpy as np
from field import sha,line,read_table,fitz,HERE,Image,io,find_peaks,Path

def run(f):
    # these are additional diagnostics after the nearest-peak read and visual review.
    cfg=json.loads((HERE/'field-plan.json').read_bytes())
    raw=f.read_bytes()
    assert sha(raw)==cfg['sha256']
    pdf=fitz.open(stream=raw,filetype='pdf')
    field=(HERE/'field.json').read_bytes()
    z=json.loads(field)['stations']
    for v,w in zip(z,read_table(pdf)):assert all(v[k]==w[k] for k in w)
    soil=[v for v in z if v['mp'] in (4,5,6)]
    minus=[v['hz'] for v in z if v not in soil]
    band=[a for a in minus if 2<=a<=2.6]
    kg=[]
    for r in soil:
        amp,hz=r['hv'],r['hz']
        df=.05 if hz==.6 else .005
        kg.append(dict(mp=r['mp'],kg=amp**2/hz,printed=8.2,hv_needed=float(np.sqrt(8.2*hz)),
                       printed_rounding_range=[(amp-.05)**2/(hz+df),(amp+.05)**2/(hz-df)]))
    images={int(k):np.array(Image.open(io.BytesIO(pdf.extract_image(v)['image'])).convert('RGB')) for k,v in cfg['xrefs'].items()}
    trials=[]
    for r in z:
        l,h=r['x']
        src=images[r['figure']][:,l:h+1]
        _,hz,y,has,gap=line(src,r['axis'],12)
        valid=(hz>=.12)&(hz<=9.)&(gap<=3)
        for prom in (.005,.015,.03,.05,.08):
            points=find_peaks(y,prominence=prom)[0]
            for lower in (.12,.4):
                pp=points[valid[points]&(hz[points]>=lower)]
                first=float(hz[pp[0]]) if len(pp) else None
                trials.append(dict(mp=r['mp'],reported_hz=r['hz'],cut=prom,low=lower,first_hz=first,
                    matches=first is not None and abs(first-r['hz'])<=.25,seen=len(pp)))
    summary=[]
    for prom in (.005,.015,.03,.05,.08):
        for lower in (.12,.4):
            records=[v for v in trials if v['cut']==prom and v['low']==lower]
            assert len(records)==37
            summary.append(dict(cut=prom,low=lower,n=sum(p['matches'] for p in records),
                outer=[p['first_hz'] for p in records if p['mp'] in (8,9,10)],
                no_peak=[p['mp'] for p in records if not p['seen']]))
    return dict(source=cfg['doi'],locations='Step 7 and equation 2 on page 4, table 1 on page 6, figures 5 to 11 and soil statement on page 10.',
                prior=sha(field),code=sha(Path(__file__).read_bytes()),exclude_only_soil=dict(n=len(minus),mean=float(np.mean(minus))),
                subset_2_to_2p6=dict(n=len(band),mean=float(np.mean(band))),
                soil_index=kg,summary=summary,records=trials,
                note='Table 1 cites a horizontal-to-vertical spectral ratio, not vibration amplitude. The first published detection threshold is unspecified. Test five prominence levels with two lower frequency bounds on the displayed red trace. No estimate of structural vulnerability. The earlier group named without_ground spans stations 7 to 37 only. Here exclude only 4 to 6, keeping the underground stations. The subset average need not be the averaging method of the authors.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pdf',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    out=run(args.pdf)
    print(out['exclude_only_soil'],out['subset_2_to_2p6'])
    for u in out['summary']:print(u['cut'],u['low'],u['n'],np.round([f or 0 for f in u['outer']],3))
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

