"""Which published detector position fits the chamber?
https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7699846483
See views/detector185/geometry.md and views/room_tie90 for evidence.
"""
import argparse
import math
import numpy as np
from scipy.ndimage import label
from zed_aperture import FT,arguments,load,shapes,held_out,collect,change,j,z,save
from zed_iron import absorber,operators
from zed_volume import bits

PLAN="https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7699846483"
EAST,NORTH=8.536305,4.27
EW,NS=14.16431,4.97459
LOW,HIGH=2.65776,3.346666666666667
FLOOR=-3.55
CASES={
    "published":(15.5,4.,0.,None),
    "lower":(13.5,4.,-2.,HIGH),
    "level":(13.5,4.,0.,HIGH),
    "without_room":(13.5,4.,-2.,None),
    "without_room_level":(13.5,4.,0.,None),
    "near_wall":(14.,4.,-2.,HIGH),
    "lower_roof":(13.5,4.,-2.,LOW),
}


def clear_room(center,ridge):
    dx,dy,h=center
    assert h-4.5*FT>=FLOOR
    room=dict(least=np.inf,most=-np.inf,weight=0.,total=0.)
    fe,metal=absorber("square")
    def remove(L,x,y,e,n,u,wt):
        L,T=fe(L,x,y,e,n,u,wt)
        X=x-z.APP[0]+dx-EAST
        Y=y-z.APP[1]+dy-NORTH
        if ridge is not None:
            assert abs(dx-EAST)+4.5*FT<=EW/2 and abs(dy-NORTH)+3*FT<=NS/2
            assert ridge<4.95 and ridge-2/3*(abs(dy-NORTH)+3*FT)>h+.5*FT
            # subtract air only up to the first side or roof plane. The proposed block always begins higher.
            a=np.full_like(e,np.inf)
            for sign in [-1,1]:
                for gap,s in [(EW/2-sign*X,sign*e),(NS/2-sign*Y,sign*n),(ridge-h-sign*Y*2/3,1+sign*n*2/3)]:
                    assert min(gap)>0
                    a=np.minimum(a,np.divide(gap,s,out=np.full_like(e,np.inf),where=s>0))
            assert a.min()>0 and a.max()<ridge-h+1.e-7
            end_x=abs(X+e*a)-EW/2
            end_y=abs(Y+n*a)-NS/2
            end_z=a+h-ridge+abs(Y+n*a)*2/3
            assert np.max(abs(np.maximum.reduce([end_x,end_y,end_z])))<1.e-7
        else:
            a=np.zeros_like(e)
        room["least"]=min(room["least"],min(a))
        room["most"]=max(room["most"],max(a))
        room["weight"]+=np.sum(wt*u)
        room["total"]+=np.sum(wt*u*a)
        return L-a,T
    return remove,room,metal


def measure(a,rows,tab,data,compare,null,joint,key,tag,reference):
    point=CASES[tag]
    a.center=point[:3]
    a.path_model,air,iron=clear_room(a.center,point[3])
    items=list(shapes(joint,key))
    masks=np.column_stack([q[2] for q in items])
    total,lost,diff,stats,geom=collect(a,rows[key],tab,masks)
    up=z.rays(a.q)[2]
    den,extrap=z.integrate(np.stack([total*up,lost*up]),a.q,2)
    w=den[data["idx"]]
    assert w.min()>0
    Y=z.integrate(diff*up,a.q,2)[:,data["row"],data["col"]]*(np.sqrt(data["b"])/w)
    out=dict(center=a.center,ridge=point[3],min_air=air['least'],max_air=air['most'],mean_vertical_air=air['total']/air['weight'],
             extrapolation=float(np.sum(data['b']*extrap[data["idx"]]/w)/data['b'].sum()),stats=stats,prior_examples={})
    for i,(group,name,mask,v) in enumerate(items):
        r=compare(Y[i],v["fit_cap"])
        out['prior_examples'][group+'/'+name]=dict(change=r['change'],extra=np.sum(Y[i]*np.sqrt(data['b'])))
        if tag=="published" and a.q==5 and a.order==5:
            expected=reference[key]["variants"]["2.0"]["cases"][group+"/"+name]["union_refit"]
            assert abs(r["change"]["refit"]-expected)<1.e-6
    if a.replay_only:
        return out
    g,stuff,M=geom
    local=dict(g,flux=g["flux"]*up.ravel()[g["index"]],den=w)
    forward,back=operators(local,data,2.)
    def actual(x):
        f=change(g,stuff,slice(None),((M@x)*g["cap"])[:,None])[0]
        return forward(f[:,0])
    for i in (0,4,11):
        np.testing.assert_allclose(actual(masks[:,i]),Y[i],atol=1.e-6,rtol=0)
    fit,_=j.background(data)
    baseline={L:null[str(L)]["refit"] for L in j.CAPS}
    seed=np.asarray(joint["extended"][key]["trials"]["None/any"]["voxel_fractions"])
    a.families=((.15,"any"),(None,"any"),(None,"equal"),(None,"floor"))
    j.solve(a,seed,data,g,stuff,M,forward,back,actual,fit,baseline,out,key)
    for name,v in out["trials"].items():
        binary=j.shape_projection(v["voxel_fractions"],v['allocation'],True)
        assert binary.sum()==2800
        v["mask"]=bits(binary)
        v["regions"]=int(label(binary.reshape(10,10,40))[1])
        if tag not in ("lower","level"):
            del v["voxel_fractions"],v["y"]
    return out


def run(a):
    a.legacy=False
    a.margin_ft=0.
    (data,d,m),raw,joint,files,rows,tab,_=load(a)
    compare,null=held_out(data,d,m)
    path=a.folder/"iron188c.json"
    files[path.name]=j.reg.digest(path)
    reference=j.json.loads(path.read_bytes())["sites"]
    report=dict(plan=PLAN,q=a.q,order=a.order,steps=a.steps,intervals=a.intervals,files=files,
            conditional="Numbers apply only to the proposed 137 m calibration, the stated tie, the assumed detector and the 750-bin model. No surveyed point identifies the exact tracking center. Aperture precedes spread here. Counts and model are not independent. Air shifts both the nominal background and the test chord before converting their ratio to the printed expected count.",
            chamber=dict(center=[EAST,NORTH],base=FLOOR,plan_size=[EW,NS],roof_slope=2/3,low=LOW,high=HIGH),
            null_error=null["None"]["refit"],sites={})
    for key in a.sites:
        report['sites'][key]={}
        for tag in a.cases:
            rec=measure(a,rows,tab,data,compare,null,joint,key,tag,reference)
            report['sites'][key][tag]=rec
            print("POSE",key,tag,round(rec['mean_vertical_air'],3),*[round(rec["bounds"][m][k],3)
                 for m in ("0.15/any","None/any") for k in ("lower","binary_upper") if "bounds" in rec],flush=True)
            save(a.out,report)


if __name__=="__main__":
    parser=arguments()
    parser.add_argument("--order",type=int,default=5)
    parser.add_argument("--cases",nargs="+",choices=CASES,default=list(CASES))
    run(parser.parse_args())
