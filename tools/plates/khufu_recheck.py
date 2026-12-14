"""Fixed-scale extrapolation on the two published overlays.
See https://github.com/kravtsovd/giza-radar-check/issues/29#issuecomment-7676075618 and khufu_recheck_plan.json.
"""
# all maps, including failed fits, are frozen before testing.
from khufu_transfer import (np,json,hashlib,Path,ArgumentParser,ROOT,section,apply,join,together,
    invert,patch_image,cv2,P,pdf,sample,B,H,Z,A,N,itertools)
PLAN=ROOT/'khufu_recheck_plan.json'
assert hashlib.sha256(PLAN.read_bytes()).hexdigest()=='d70b2b59a7a9a40327c911c04d777a0e576529e2320d26477425247b86b1029c'
PRIOR=ROOT/'khufu_transfer.json'
assert hashlib.sha256(PRIOR.read_bytes()).hexdigest()=='2edccb0aa664fbe95368b4ee3560622e0e8bbd2b76802e5d179158af5ae421c3'
IN=np.array(P['bounds_xyxy_exclusive']['24'],float)
def compare(left,right,k):
    dirs=np.array([[0,0]]+[[a,0] for a in [-32,-16,16,32]]+[[0,a] for a in [-32,-16,16,32]])
    rows=[]
    yy,xx=np.mgrid[-11:12,-11:12]
    for i,j in itertools.product(range(16),repeat=2):
        x,y=54+27*i,50+24*j
        pts=apply(k,(np.dstack((xx+x,yy+y))+.5)/N)*N-.5
        q=pts[None]+dirs[:,None,None,:]
        if np.min(q)<0 or np.max(q)>N-1:continue
        z=cv2.remap(right,q.reshape(-1,23,2).astype('f'),None,cv2.INTER_LINEAR).reshape(9,-1).astype(float)
        p=left[y-11:y+12,x-11:x+12].ravel().astype(float)
        p-=p.mean()
        z-=z.mean(axis=1,keepdims=True)
        s=np.linalg.norm(p)*np.linalg.norm(z,axis=1)
        flat=bool(np.min(s)<1e-12)
        r=np.sum(z*p,axis=1)/np.maximum(s,1e-12)
        assert np.isfinite(r).all() and np.max(abs(r))<1+1e-8
        gain=float(r[0]-np.median(r[1:])) if not flat else -2.
        win=not flat and r[0]>=.45 and r[0]>max(r[1:]) and gain>=.30
        rows.append(dict(x=x,y=y,r=r.tolist(),flat=flat,gain=gain,hit=bool(win)))
    def stats(data):
        hits=[s for s in data if s['hit']]
        counts=[sum(2*(s['x']>=N/2)+(s['y']>=N/2)==i for s in hits) for i in range(4)]
        span=[float(np.ptp([s[key] for s in hits])/N) if hits else 0. for key in ['x','y']]
        return dict(sites=len(data),matches=len(hits),span=span,quadrants=counts,
            median_r=float(np.median([s['r'][0] for s in data])),
            gain=float(np.median([s['gain'] for s in data])),flat=sum(s['flat'] for s in data))
    all_=stats(rows)
    deep=stats([s for s in rows if (s['y']+.5)/N>.70])
    ok=(all_['matches']>=40 and min(all_['span'])>=.50 and sum(n>=5 for n in all_['quadrants'])>=3
        and all_['gain']>=.20 and deep['matches']>=10 and deep['gain']>=.20)
    return dict(passed=bool(ok),whole=all_,lower=deep,rows=rows)

def measure(frame,k):
    plan=section.PLAN
    roi=plan['rectangles']['24']
    raw=section.clipped(frame,roi)
    m,err=section.decode(raw,frame,plan['bar'])
    mask=section.valid_mask(24,err)
    h,w=m.shape
    gy,gx=np.mgrid[:h,:w]
    uv=(np.dstack((gx,gy))+.5+roi[:2]-IN[:2])/(IN[2:]-IN[:2])
    pq=apply(k,uv)
    pos=pq*(A[2:]-A[:2])+A[:2]-.5
    inside=((pq>0)&(pq<1)).all(axis=2)
    area={}
    for label in ('ideal_vertices','visible_vertices'):
        verts=plan['pyramid'][label]
        roof=np.interp(pos[:,:,0],*np.asarray(verts).T)
        py=pos[:,:,1]
        table={}
        for name,region in [('above',py<roof),('inside',(py>=roof)&(py<verts[0][1])),
                            ('below',py>=verts[0][1]),('below_within_image',(py>=verts[0][1])&inside)]:
            a=m[region&mask]
            table[name]=dict(share=float(region.mean()),valid=int(a.size),mean=float(a.mean()),median=float(np.median(a)))
        area[label]=table
    ruler=50/np.linalg.norm(np.diff(np.asarray(plan['ruler']['endpoints']),axis=0))
    ratio=(A[2:]-A[:2])*k[0]/(IN[2:]-IN[:2])
    scales={}
    for name,length in [('ruler',ruler),('ideal',[B/(1290-15),H/(865-60)])]:
        dx,dy=ratio*length
        scales[name]=dict(m_per_px=[dx,dy],width_to_height=dx/dy,
            lags_m=dict(horizontal52=52*dx,vertical18=18*dy,vertical19=19*dy,vertical22=22*dy))
    return dict(scales=scales,area=area,affine=k.tolist(),overlap=float(inside.mean()))
def run(source,out):
    assert hashlib.sha256(source.read_bytes()).hexdigest()==P['sha256']
    result=dict(plan=hashlib.sha256(PLAN.read_bytes()).hexdigest(),source=P['sha256'],
                prior=hashlib.sha256(PRIOR.read_bytes()).hexdigest(),bounds=IN.tolist())
    prior=json.loads(PRIOR.read_bytes())
    with pdf.open(source) as doc:
        fig,other=sample(doc,24),sample(doc,54)
    for channel,green in [('red_blue',False),('green',True)]:
        f=patch_image(fig,IN,green)
        a=patch_image(fig,A,green)
        z=patch_image(other,Z,green)
        links={}
        for key,l,r in [('24b_24a',f,a),('24b_54b',f,z),('54b_24a',z,a)]:
            o=prior[channel]['links'][key]
            model=np.array(o['model']['fit'])
            row=compare(l,r,model)
            print(channel,key,row['passed'],row['whole'],row['lower'],flush=True)
            links[key]=row
        def read(i=None):
            models=[]
            for key,test in links.items():
                entry=prior[channel]['links'][key]
                v=entry['model'] if i is None else entry['quarters'][i]
                models.append(dict(passed=test['passed'],fit=v['fit']) if v else None)
            return join(models)
        comparison=read()
        combined=bool(comparison.get('discrepancy_m',1e6)<=3)
        checks={}
        if combined:
            p,q,d=(np.array(v['model']['fit']) for v in prior[channel]['links'].values())
            checks=dict(direct=measure(fig,p),via_54=measure(fig,together(q,d)))
        result[channel]=dict(links=links,comparison=comparison,qualified=combined,
            sensitivity=[read(i) for i in range(4)],calibration=checks)
        print(channel,combined,comparison.get('discrepancy_m'),flush=True)
    out.write_text(json.dumps(result,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('source',type=Path)
    ap.add_argument('out',type=Path)
    run(**vars(ap.parse_args()))
