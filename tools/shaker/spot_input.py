"""SPAN and published sample locations for each processed acquisition. No looking at transfer velocities in training."""
# all five observed range rows are independent before cross-correlation. Fetch only these 3000-column lines.
import sys, argparse, requests
from fetch import sha, read, dump, header, HERE, Path, np, meta
from trento_check import SELECTION

def config(d):
    key,f=(HERE/'spot_plan.sha256').read_text().split()
    assert sha((HERE/f).read_bytes())==key
    protocol=read(HERE/f)
    fields=protocol['test_fields']
    settings={r[0]:dict(zip(fields,r)) for r in protocol['rows']}
    assert sum(q['count'] for q in settings.values())==360
    sources=read(HERE/'sources.json')
    cases={t['test']:t for t in sources['scenes']}
    assert sha((d/'selection4.json').read_bytes())==SELECTION
    cases[4]=read(d/'selection4.json')['input']
    return protocol,settings,cases

def obtain(d,row):
    t=row['test']
    f=d/f'spot{t}.npy'
    j=d/f'spot{t}_input.json'
    if f.exists() and j.exists():
        assert read(j)['hash']==sha(f.read_bytes())
        return
    with requests.Session() as s:
        get,tag,xml,z,offset=header(row['url'],row['bytes'],s)
        assert sha(xml)==row['xml_sha256']
        r,c=row['candidate_row_col']
        assert r+3<=z['first_segment_rows'] and 1500<=c<=z['NumCols']-1500
        buf=[]
        for ir in range(r-2,r+3):
            p=offset+8*(ir*z['NumCols']+c-1500)
            value,etag=get(p,p+8*3000)
            assert etag==tag
            buf.append(np.frombuffer(value,dtype='>c8'))
    arr=np.stack(buf)
    a=np.load(d/f't{t}.npy',allow_pickle=False)
    r0,c0=read(d/f't{t}.json')['origin']
    L=max(c-1500,c0)
    R=min(c+1500,c0+a.shape[1])
    sub=a[r-r0-2:r-r0+3,L-c0:R-c0]
    assert R-L>=1200
    assert np.array_equal(arr[:,L-c+1500:R-c+1500],sub)
    np.save(f,arr,allow_pickle=False)
    dump(j,dict(hash=sha(f.read_bytes()),source=row['url'],checked_pixels=sub.size,etag=tag,
        raw_equal=True,shape=arr.shape,core=row['candidate_row_col']))
    print(t,arr.shape,'checked',sub.size,flush=True)

def digitize(path,q,time_only=False):
    import fitz
    assert sha(path.read_bytes())==read(HERE/'sources.json')['sha256_pdf']
    i=q['number']-1
    with fitz.open(path) as doc:
        strokes=doc[11+i//2].get_drawings()
    boxes=[x['rect'] for x in strokes if x['type']=='f' and len(x['items'])==1 and x['items'][0][0]=='re'
           and 150<x['rect'].width<250 and 85<x['rect'].height<180]
    b=boxes[2*(i%2)]
    xt,yt,markers=[],[],[]
    for x in strokes:
        if x['type']!='s': continue
        r=x['rect']
        if abs(r.y1-b.y1)<.01 and r.width<.001 and 1<r.height<5 and b.x0-.01<=r.x0<=b.x1+.01:xt.append(r.x0)
        if abs(r.x0-b.x0)<.01 and r.height<.001 and 1<r.width<5 and b.y0-.01<=r.y0<=b.y1+.01:yt.append(r.y0)
        if b.intersects(r) and tuple(x['color'])==(1,0,0) and len(x['items'])==2:
            markers.append(((r.x0+r.x1)*.5,(r.y0+r.y1)*.5))
    assert len(markers)==q['count']
    def axis(ticks,first,step):
        labels=first+np.arange(len(ticks))*step
        g=np.poly1d(np.polyfit(ticks,labels,1))
        assert len(ticks)>=3 and np.max(np.abs(g(ticks)-labels))<.002*step
        return g
    x,y=np.array(sorted(markers)).T
    t=axis(sorted(xt),q['first_x_tick'],q['x_step_s'])(x)
    assert np.all(np.diff(t)>0)
    if time_only:return t
    v=axis(sorted(yt,reverse=True),q['first_y_tick'],q['y_step_mm_s'])(y)
    assert abs(v.mean())<.01
    return t,v

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--pdf',type=Path,required=True)
    a=p.parse_args()
    proto,settings,cases=config(a.folder)
    for n,q in settings.items():
        t=digitize(a.pdf,q,True)
        obtain(a.folder,cases[n])

