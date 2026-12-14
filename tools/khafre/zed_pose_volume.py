"""Air budget with the detector inside Belzoni's chamber.
https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7699846483
https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7699345685
"""
import json
import numpy as np
from zed_pose import CASES,clear_room
from zed_aperture import arguments,load,j,z,collect,reg,save
from zed_volume import examine


def main():
    p=arguments()
    p.add_argument("--case",choices=["lower","level"],required=True)
    p.add_argument("--scale",type=int,choices=[1,2],required=True)
    a=p.parse_args()
    a.order=3
    a.legacy=False
    a.margin_ft=0.
    assert a.q==9 and not a.replay_only
    (data,d,m),_,_,files,rows,tab,_=load(a)
    a.grid=[v*a.scale for v in j.GRID]
    path=a.folder/"pose190b.json"
    seeds=json.loads(path.read_bytes())
    assert a.q==seeds["q"] and a.order==seeds["order"]
    files[path.name]=reg.digest(path)
    point=CASES[a.case]
    a.center=point[:3]
    report=dict(sources=files,center=a.center,ridge=point[3],
                steps=a.steps,q=a.q,order=a.order,grid=a.grid,intervals=a.intervals,
                note="Fixed conditional geometry. A demonstrated amount and an excluded range. Neither a confidence interval nor a detector survey. Aperture before spread. Masks use C order and little-endian bits.",sites={})
    for key in a.sites:
        # carry identical paths, cosine, projected efficiency and room air into the volume bound. Check the two solutions from the previous fixed volume.
        old=seeds["sites"][key][a.case]
        a.path_model,air,iron=clear_room(a.center,point[3])
        seed=np.array(old['trials']['None/any']['voxel_fractions']).reshape(10,10,40)
        for axis in range(3):
            seed=seed.repeat(a.scale,axis=axis)
        total,_,_,stats,(g,stuff,M)=collect(a,rows[key],tab,seed.reshape(-1,1))
        up=z.rays(a.q)[2]
        den=z.integrate((total*up)[None,:,:],a.q,2)[0]
        g.update(flux=g["flux"]*up.ravel()[g["index"]],den=den[data["idx"]])
        assert np.min(g["den"])>0
        result=examine(a,key,{key:old},rows[key],tab,data,None,geometry=(g,stuff,M))
        report["sites"][key]=result
        save(a.out,report)
        del g,stuff,M


if __name__=="__main__":
    main()

