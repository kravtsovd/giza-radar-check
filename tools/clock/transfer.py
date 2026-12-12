"""Test a frozen pixel mapping on unmatched training locations and angles. See native-transfer-plan.json."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from scipy import fft
from native import ROOT,SHAPE,locked,digest,getscene,grid,raw_view,coh
from pixel_map import mapping,angular_image,pair


def run(args):
    pins=locked()
    for lock in ['native-calibration.sha256','native-transfer.sha256']:
        for line in (ROOT/lock).read_text().strip().splitlines():
            code,name=line.split()
            assert code==digest((ROOT/name).read_bytes())
            pins[name]=code
    plan=json.loads((ROOT/'native-transfer-plan.json').read_bytes())
    report=dict(pins=pins,question=plan['question'],rows=[],raw=[],sites=plan['sites'])
    for day in plan['dates']:
        model=plan['frozen_map'][day]
        assert all(abs(mapping(day)[k]-v)<1e-9 for k,v in model.items())
        info=getscene(args.work,args.root,args.raw,day)
        sc=info['sc']
        g=sc.g
        z=grid(info,plan['sites'])
        # translations are controls in image coordinates, never applied to the target.
        du,dv=[round(8/g[k+'_sample_spacing']) for k in ('col','row')]
        for angle in plan['angles']:
            yy,entry=raw_view(info,z,angle)
            report['raw'].append(dict(day=day,angle=angle,**entry))
            if args.save:
                args.save.mkdir(exist_ok=True,parents=True)
                np.savez_compressed(args.save/f'transfer_{day}_{angle}.npz',rc=z['rc'],raw=yy)
            for j,site in enumerate(plan['sites']):
                y,wrong=yy[0,j],yy[1,j].conj()
                rc=z['rc'][j]
                img=fft.fft2(sc.read(rc-np.array(SHAPE)//2,SHAPE),workers=1)
                row=dict(day=day,site=site,angle=angle,center=rc.tolist())
                for name,scale,lag in [('identity',1.,0.),('range',1.,model['range_lag']),
                                     ('azimuth',model['az_scale'],0.),('corrected',model['az_scale'],model['range_lag'])]:
                    reader=angular_image(img,sc,angle,rc,scale,lag)
                    pattern=reader()
                    m=pair(y,pattern)
                    c=m['coherence']
                    off=[coh(y,reader(k)) for k in [(-du,0),(du,0),(0,-dv),(0,dv)]]
                    opp=coh(y,angular_image(img,sc,-angle,rc,scale,lag)())
                    bad=coh(wrong,pattern)
                    passed=c>=.55 and m['rho']>=.55 and c>max([opp,bad]+off)
                    m.update(opposite=opp,wrong_sign=bad,displaced=off,passes=passed,strong=passed and c>=.90 and m['rho']>=.80)
                    row[name]=m
                report['rows'].append(row)
                print(day,angle,site,*[round(row[k]['coherence'],4) for k in ('identity','range','azimuth','corrected')],round(row['corrected']['rho'],4),flush=True)
        sc.f.close()
    summary={}
    for family in ['identity','range','azimuth','corrected']:
        allrows=report['rows']
        blocks=[[row[family] for row in allrows if row['day']==d and row['angle']==t] for d in plan['dates'] for t in plan['angles']]
        assert len(blocks)==4 and all(len(x)==4 for x in blocks)
        counts=[sum(r['passes'] for r in block) for block in blocks]
        data=[row[family] for row in allrows]
        def stat(k):
            return [float(r) for r in np.quantile([r[k] for r in data],[0,.5,1])]
        summary[family]=dict(by_date_angle=counts,passes=sum(counts),meets_gate=min(counts)>=3,
            strong=sum(r['strong'] for r in data),coherence=stat('coherence'),rho=stat('rho'),
            largest_control=max(max([r['opposite'],r['wrong_sign']]+r['displaced']) for r in data))
    report.update(summary=summary,passed=summary['corrected']['meets_gate'],strong=summary['corrected']['strong']==16)
    print(summary['corrected'],flush=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--raw',type=Path,required=True)
    ap.add_argument('--save',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    run(ap.parse_args())

