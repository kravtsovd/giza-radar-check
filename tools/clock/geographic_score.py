"""Carry the same dual-lane time-transfer criterion to three declared path conventions.
https://github.com/kravtsovd/giza-radar-check/issues/22
"""
from argparse import Namespace
from geographic import (ROOT,SPEC,PATHS,read,filehash,np,json,Path,ArgumentParser,CENTERS,unpack,DAYS)
from motion_io import PLAN
import chirp


def fraction(z):
    n=len(z)
    total=np.zeros(264,complex)
    mag=np.zeros(264)
    for a in range(0,n,2048):
        r=z[a:a+2048].astype(complex)
        total+=r.sum(axis=0)
        mag+=np.sum(abs(r)**2,axis=0)
    ans=abs(total)**2/(mag*n)
    assert np.min(ans)>=0 and np.max(ans)<=1.
    return dict(center=ans[CENTERS],median_neighbors=[np.median(ans[j+1:j+33]) for j in CENTERS],
                all_median=np.median(ans),maximum=max(ans))


def get_series(work,day,path,store):
    # use the same reads and timestamps. Only the two already separated arrays differ.
    t,src,ref=chirp.inputs(work,day)
    source=work/'ground'/day
    audit=read(source/'result.json')
    assert audit['setup']['time']==ref['primary']['time']
    assert audit['setup']['previous']==ref['bands'] and audit['setup']['plan']==filehash(SPEC)
    assert audit['setup']['code']==filehash(ROOT/'geographic.py')
    assert audit['run']==filehash(source/'run.json')
    file=source/(path+'.npy')
    assert filehash(file)==audit['series'][path]
    y=np.load(file,mmap_mode='r',allow_pickle=False)
    assert y.shape==(len(t),264,2)
    if day not in store:
        store[day]={'image':[fraction(z) for z,k in src[1:]]}
    ref=dict(primary=ref['primary'],previous=ref['bands'],bands=audit['series'][path],
           path=path,record=filehash(source/'result.json'),window='same projected RF support')
    result=[src[0],(y[:,:,0],src[1][1]),(y[:,:,1],src[2][1])]
    store[day][path]=[fraction(z) for z,k in result[1:]]
    return t,result,ref


def main(a):
    modes={}
    records={}
    power={}
    for day in DAYS:
        x=read(a.work/'ground'/day/'result.json')
        records[day]=x
        assert x['setup']['plan']==filehash(SPEC)
        assert x['direct_error']<.005 and x['image_error']<1.e-6
    for path in PATHS:
        output=a.work/f'geo_{path}.json'
        print('processing',path,flush=True)
        def reader(work,day):return get_series(work,day,path,power)
        chirp.report(Namespace(**vars(a),out=output),reader)
        r=read(output)
        modes[path]=dict(digest=filehash(output),hits=r['hits'],totals=r['totals'],
                         sites={day:[dict(hz=t['hz'],site=t['site'],call=t['call'],phase=t['phase'])
                                 for t in d['measured'] if t['call']!='none' or (t['site']=='King' and t['hz']==12500)]
                                for day,d in r['inputs'].items()})
    val=dict(plan=filehash(SPEC),prior=filehash(ROOT/'chirp-plan.json'),geometry=records,modes=modes,
             coherent_power=power,positions=PLAN['sites'],sources=[read(SPEC)['prior'],read(SPEC)['origin']],
             power='Squared magnitude of the complex mean divided by mean power across the whole aperture. This is the constant fraction, not a test for a correct range.')
    dest=a.work/'geo_scored.json'
    dest.write_text(json.dumps(val,default=unpack,indent=1,allow_nan=False)+'\n')
    print(filehash(dest))


if __name__=='__main__':
    p=ArgumentParser()
    for name in ['work','root','raw']:p.add_argument('--'+name,type=Path,required=True)
    main(p.parse_args())

