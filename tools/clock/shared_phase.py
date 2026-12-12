"""Cross-check a scene-wide phase estimate in disjoint training and test areas."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from scipy import fft
from native import SHAPE,H,C,hann
from through import compare
from pull import MAP,getscene
from motion_io import data,read,ROOT,CENTERS,unpack,filehash,DAYS

TRAIN=np.r_[8:16:2,24:32:2]
HOLD=np.arange(9,16,2)
ALL=np.r_[CENTERS,264:288]
NOTE="""Estimate a unit phase at each look from four reference sites and their four bright points only. Apply the same correction to the four held sites and to the pyramid projections. Coherence permits just one overall complex factor. The correction is a test for a phase convention shared across sites. A common phase shared by all returns cannot demonstrate vibration. A phase learned from the image cannot independently validate that image."""


def angles(info,y,day,meta):
    sc=info['sc']
    g=sc.g
    fc=2*sc.collect['radar']['center_frequency']/C
    ka=fft.fftfreq(SHAPE[0],g['col_sample_spacing'])[:,None]
    kr=fft.fftfreq(SHAPE[1],g['row_sample_spacing'])[None,:]
    band=sc.im['processed_range_bandwidth']*.6/C
    theta=np.arctan2(MAP[day]['az_scale']*ka,fc+kr)
    rad=info['theta']
    v=np.arange(int(np.ceil(min(rad)/H))+1,int(np.floor(max(rad)/H)))*H
    source=np.zeros((len(v),len(ALL)),complex)
    dest=np.zeros_like(source)
    keep=np.where(np.broadcast_to(abs(kr)<band,theta.shape))
    masks=[]
    for j,t in enumerate(v):
        q=np.where(abs(theta[keep]-t)<H)[0]
        ix=keep[0][q],keep[1][q]
        w=hann((theta[ix]-t)/H)*hann(kr[0,ix[1]]/band)
        masks.append((ix,w))
        pulses=np.flatnonzero(abs(rad-t)<H)
        source[j]=np.average(y[np.ix_(pulses,ALL)],axis=0,weights=hann((rad[pulses]-t)/H))
    for i,rc in enumerate(np.asarray(meta['rc'])[ALL]):
        z=fft.fft2(fft.ifftshift(sc.read(rc-np.array(SHAPE)//2,SHAPE)),workers=1)
        for j,(ix,w) in enumerate(masks):dest[j,i]=np.sum(z[ix]*w)/z.size
    return v,source,dest


def correction(raw,img,p):
    ref=(np.conj(raw[:,p])*img[:,p]).sum(axis=1)
    assert min(abs(ref))>0
    return ref/abs(ref)


def study(u,z,order,baseline):
    a=compare(u[:,order],z[:,order])
    before=[compare(u[:,j],z[:,j])['complex_coherence'] for j in order]
    assert abs(a['complex_coherence']-baseline)<1e-6
    m=correction(u,z,TRAIN)
    raw=u*m[:,None]
    b=compare(raw[:,order],z[:,order])
    after=[compare(raw[:,j],z[:,j])['complex_coherence'] for j in order]
    delta=np.asarray(after)-before
    return dict(before=a,after=b,indices=ALL[order],before_each=before,after_each=after,median_gain=np.median(delta),
                passes=bool(b['complex_coherence']>=.8 and np.median(delta)>=.2))


def day_result(args,day):
    t,y,k,ref=data(args.work,day)
    old=read(ROOT/'through-results.json')['dates'][day]['comparison']
    sc=getscene(args.work,args.root,args.raw,day)
    geom=read(args.work/'pass'/day/'layout.json')['geometry']
    assert not set(ALL[TRAIN])&set(ALL[HOLD]) and np.all(ALL[TRAIN]>=264)
    v,u,z=angles(sc,y,day,geom)
    assert np.array_equal(v,old['angles'])
    m=correction(u,z,TRAIN)
    drift=np.unwrap(np.angle(m))
    centers=np.arange(8)
    result={name:study(u,z,ids,old['pooled'][name]['complex_coherence'])
               for name,ids in dict(held=HOLD,centers=centers,bright=np.arange(16,32),reference=np.arange(8,16),all=np.arange(32)).items()}
    other=compare((u*m[:,None])[:,HOLD+16],z[:,HOLD+16])
    phase=dict(angle=v,phase_unwrapped=drift,range_rad=np.ptp(drift),max_phase_step_rad=max(abs(np.diff(drift))),
        time_s=np.interp(v,np.sort(sc['theta']),t[np.argsort(sc['theta'])]),
        endpoints_rad=[min(sc['theta']),max(sc['theta'])])
    sc['sc'].f.close()
    for n in ['held','centers']:print(day,n,result[n]['before']['complex_coherence'],result[n]['after']['complex_coherence'],result[n]['median_gain'],result[n]['passes'])
    return dict(series=ref,pooled=result,phase=phase,bright_held_only=other,training_indices=ALL[TRAIN])


if __name__=='__main__':
    ap=ArgumentParser()
    for k in ('work','root','raw','out'):ap.add_argument('--'+k,required=True,type=Path)
    args=ap.parse_args()
    record=dict(method=NOTE,plan=filehash(ROOT/'transfer-phase-plan.json'),source=filehash(Path(__file__)),
        prior=filehash(ROOT/'through-results.json'),dates={day:day_result(args,day) for day in DAYS})
    args.out.write_text(json.dumps(record,allow_nan=False,indent=2,default=unpack)+'\n')
    print(filehash(args.out))

