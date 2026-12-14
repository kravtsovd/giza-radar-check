"""Literal conversion of slide scales and a descriptive check of quiet trace coincidences.
Inputs: eva_readings.json and the independent extraction in zed_field.json, Figure 3.
"""
import argparse,json
from pathlib import Path
HERE=Path(__file__).resolve().parent


def summary():
    ev=json.loads((HERE/'eva_readings.json').read_bytes())
    raw=json.loads((HERE/'zed_field.json').read_bytes())['chamber_quiet']
    quiet=raw['peaks']
    matches={}
    for hz in [16.45,29.497,32.9,35.311,48.8,78,92.4986,128]:
        q=min(quiet,key=lambda z:abs(z['Hz']-hz))
        matches[hz]=dict(closest=q['Hz'],gap=abs(q['Hz']-hz),prominence=q['prominence_dB_figure'],
            prominence_rank=1+sum(p['prominence_dB_figure']>q['prominence_dB_figure'] for p in quiet))
    # keep overlaps from different peaks from counting the same frequency twice.
    def coverage(tol,xmin,xmax,threshold=0.):
        covered=0.
        end=xmin
        for p in sorted(quiet,key=lambda p:p['Hz']):
            if p['prominence_dB_figure']<threshold:continue
            a,b=max(end,p['Hz']-tol),min(xmax,p['Hz']+tol)
            if b>a:
                covered+=b-a
                end=b
        return covered/(xmax-xmin)
    scenarios=[dict(hz=[lo,hi],tolerance=tol,threshold_dB=pr,fraction=coverage(tol,lo,hi,pr))
        for lo,hi in ((9.5,140),(53,140)) for tol in (.9,1.7,2.6) for pr in (0.,10.)]
    dims=[]
    for slide in ev['slides']:
        d=dict(room=slide['room'],inferred_unit_m=[x/y for x,y in zip(slide['printed_m'],slide['cubits'])])
        if 'inches' in slide:
            lengths=[n*.0254 for n in slide['inches']]
            d.update(survey_m=lengths,fraction_of_survey=[x/y for x,y in zip(slide['printed_m'],lengths)])
            assert d['survey_m']==slide['survey_m'] and d['fraction_of_survey']==slide['printed_fraction']
        assert d['inferred_unit_m']==slide['implied_cubit_m']
        dims.append(d)
    return dict(dimensions=dims,number_of_peaks=len(quiet),quiet_matches=matches,coverage=scenarios,
        interpretation='Fraction of a line segment covered by tolerance intervals. Exploratory. No random or independent sampling assumption. Widths use the trace reading accuracy, display resolution and their sum, not confidence bounds.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    args.out.write_text(json.dumps(summary(),indent=1,allow_nan=False)+'\n')
