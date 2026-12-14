"""Read the six public comparisons. The significance values are copied as reported.
This is a join across dates, not a recomputation of the original displacement fields.
https://github.com/gabriele-marc69/Piramidi/tree/4167c9c5a557470424ee003d0634979fcd8daec8/capella/confronto
"""
import argparse
from pathlib import Path
import hashlib,json
from urllib.request import urlopen

LINK='https://raw.githubusercontent.com/gabriele-marc69/Piramidi/4167c9c5a557470424ee003d0634979fcd8daec8/capella/confronto/confronto_'
DATES=['20240916','20241004']
SITES=['khafre','khufu','menkaure']
SIGNATURES=['e0d8b88bef8696c22f22b1ad1ed41458c0d6478058ad0f88b8f6d54e0ab869a7','1eb511aaed2035dca7a9c6583dfde49c5659911ff04b12a0792d73e936bd993f','828082603f1ab69ec08b2a49fdee6015c3b154a70b8834d52dce07ee08287e25','edb3115976484aaeb39122df1407caa22451ff45d7343390f9c241de40b36f99','a104428f6f7dd2123cb925d55834d7d2a570db462b291a78e148a443cec315f8','bf655fcc5e3b6797e0ad3935daa3df152e6c58403218f16d57c70398517ad60f']


def archive(local):
    out=[]
    targets={}
    for date in DATES:
        for site in SITES:
            url=LINK+date+'_'+site+'.json'
            if local is None:
                with urlopen(url,timeout=30) as r:b=r.read()
            else:b=(local/('piramidi-'+date+'-'+site+'.json')).read_bytes()
            digest=hashlib.sha256(b).hexdigest()
            assert digest==SIGNATURES[len(out)]
            record=json.loads(b)
            assert record['piramide']==site and date in record['cphd']
            q=record['stadi']
            v=q['6_volume']
            w=v['a_parita_di_profondita']
            scores=q['7_parti_note']
            for row in scores:
                # row zero is an aggregate. Compare only dated instances of the same numbered, named structure.
                if row['n']==0:continue
                key=site+'_'+str(row['n'])
                if key not in targets:targets[key]=dict(site=site,order=row['n'],name=row['nome'],dates={})
                t=targets[key]
                assert row['nome']==t['name'] and date not in t['dates']
                t['dates'][date]={a:row[a+'_p'] for a in ('paper','bp19')}
            out.append(dict(date=date,site=site,source=url,sha256=digest,
                individuals=sum(1 for row in scores if row['n']),total_cells=v['cubi'],
                profile=v['corr_profili_medi_in_profondita'],rho_median=w['spearman_mediana'],
                top_percent_joint=w['top1_sovrapposizione'],pooled_top=v['top1_sovrapposizione'],
                maximum_readable_m=q['5_fase']['bp19']['profondita_max_leggibile_m']))
    results=[]
    for site in SITES:
        for method in ['paper','bp19']:
            sample=[q for q in targets.values() if q['site']==site]
            passed={d:[q['order'] for q in sample if q['dates'][d][method]<.05] for d in DATES}
            common=set(passed[DATES[0]])&set(passed[DATES[1]])
            worst=[max(q['dates'][d][method] for d in DATES) for q in sample]
            results.append(dict(site=site,method=method,n=len(sample),below_by_date=passed,
                                same_below_both=sorted(common),minimum_worse_day=min(worst,default=None)))
    assert len(targets)==30
    return dict(condition='Identical site, number, name and method. Both reported p values below 0.05. Pooled row zero excluded.',source_files=out,check=results,individuals=targets)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local',type=Path)
    print(json.dumps(archive(p.parse_args().local),indent=2,ensure_ascii=False,allow_nan=False))

