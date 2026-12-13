"""Fix sites and comparisons using only static texture. Input from bridge_native.py and bridge_map.py."""
from bridge_native import np, Path, read, dump, sha, argparse, BRIDGE, THESIS, bands
from scipy import ndimage as ndi

SHIFT=np.array([-.23784,-.42353])
BASE=np.array([12920,17508])
OFFSETS=np.r_[-np.arange(160,1601,96),np.arange(160,1601,96)]


def assemble(d):
    native=read(d/'native.json')
    assert native['thesis']==THESIS and np.max(abs(native['shift']-SHIFT))<.001
    assert (native['integer_origin']==BASE).all()
    assert sha((d/'bridge.npy').read_bytes())==BRIDGE
    start=np.array(read(d/'bridge.json')['origin'])
    # apply exactly one bulk interpolation. Estimate no motion here.
    field=abs(bands(np.load(d/'bridge.npy',allow_pickle=False))(SHIFT))
    spots={a['label']:BASE+np.array(a['paper'])-[1,4200] for a in native['sites']}
    shape=read(d/'registration.json')['1196']
    obs=shape['observations']
    for key,q in obs.items():
        spots[key]=np.rint(np.array(q['pixel'])-SHIFT).astype(int)
        y,x=spots[key]-start
        part=field[y-12:y+13,x-12:x+13]
        yy,xx=np.mgrid[-12:13,-12:13]
        dy,dx=shape['steps']
        inside=(yy/dy)**2+(xx/dx)**2<=2.5**2
        j=np.array(np.unravel_index(np.where(inside,part,-1.).argmax(),part.shape))-12
        spots[key+'B']=spots[key]+j
    ordered={a['label']:a['example'] for a in native['sites'] if a['example'] is not None}
    assert len(spots)==18 and ordered=={'T2':1,'T6':2,'T9':3}
    return field,spots,ordered,start


def blocks(field,spots,start):
    energy=np.sqrt(np.maximum(0.,ndi.uniform_filter1d(field.astype(float)**2,size=7,axis=1)))
    bands={}
    audit={}
    for name,q in spots.items():
        y,x=q-start
        e=energy[y,x]
        a=field[y,x]
        chosen=[]
        deltas=[]
        raw=[]
        for off in OFFSETS:
            c=x+off
            raw.append(float(20*np.log10(energy[y,c]/e)))
            # Partition each side at 96-pixel intervals. Match two brightnesses with row and column tie-breaks.
            rr,cc=np.mgrid[y-8:y+9,c-39:c+40]
            be=energy[rr,cc]/e
            ba=field[rr,cc]/a
            dist=np.log(be)**2+np.log(ba)**2
            r=dist.argmin()
            chosen.append([int(rr.flat[r]+start[0]),int(cc.flat[r]+start[1])])
            deltas.append([float(20*np.log10(k.flat[r])) for k in (be,ba)])
        bands[name]=chosen
        audit[name]=dict(target_db=float(20*np.log10(e)),shifted_db=raw,matched_db=deltas)
    return bands,audit


def remote(field,spots,start):
    # The same-line controls can lie on dark water. Search a broader region for pairs close in both measurements.
    from scipy.spatial import cKDTree
    rms=np.sqrt(np.maximum(0.,ndi.uniform_filter1d(field.astype(float)**2,size=7,axis=1)))
    mask=np.zeros(field.shape,bool)
    mask[12855-start[0]:13510-start[0],90:-90]=True
    mask[:,17380-start[1]:18000-start[1]]=False
    rr,cc=np.where(mask)
    feature=np.log(np.maximum(np.c_[rms[rr,cc],field[rr,cc]],1.e-8))
    tree=cKDTree(feature)
    keys=list(spots)
    order=np.argsort([-rms[tuple(spots[k]-start)] for k in keys],kind='stable')
    rows={}
    quality={}
    for h in order:
        key=keys[h]
        y,x=spots[key]-start
        desired=np.log([rms[y,x],field[y,x]])
        delta,ids=tree.query(desired,k=25000)
        pos=np.lexsort((cc[ids],rr[ids],delta))
        taken=[]
        diffs=[]
        for idx in ids[pos]:
            i,j=int(rr[idx]),int(cc[idx])
            if not mask[i,j]:continue
            mask[i-9:i+10,j-24:j+25]=False
            taken.append([int(start[0]+i),int(start[1]+j)])
            diffs.append((feature[idx]-desired)*20/np.log(10))
            if len(taken)==32:break
        assert len(taken)==32
        rows[key]=taken
        quality[key]=np.array(diffs)
    return rows,quality


def coordinates(d):
    f,spots,ordered,start=assemble(d)
    match,audit=blocks(f,spots,start)
    pool,diff=remote(f,spots,start)
    t_keys=list(ordered)
    targets=[f'T{k+1}' for k in range(10)]
    tally={}
    for tag,keys in [('all',targets),('examples',t_keys),('other',[i for i in targets if i not in t_keys])]:
        shifts=np.array([audit[k]['shifted_db'] for k in keys]).ravel()
        pairs=np.array([audit[k]['matched_db'] for k in keys]).reshape(-1,2)
        duplicates=[len(keys)-len(set(tuple(match[k][j]) for k in keys)) for j in range(len(OFFSETS))]
        distant=np.vstack([diff[k] for k in keys])
        tally[tag]=dict(sites=len(keys),pairs=len(shifts),raw_within_3=int((abs(shifts)<=3).sum()),
                        rms_within_3=int((abs(pairs[:,0])<=3).sum()),centre_within_3=int((abs(pairs[:,1])<=3).sum()),
                        both_within_3=int((abs(pairs)<=3).all(axis=1).sum()),duplicate=sum(duplicates),pool_within_3=int((abs(distant)<=3).all(axis=1).sum()),pool_max=float(abs(distant).max()))
    plan=dict(array='Zero-based full SICD [row, column] plus shared fractional shift, including controls.',
              shift=SHIFT,nominal=spots,examples=ordered,off_structure_az_shifts=OFFSETS,
              matches=match,remote=pool,reference=BRIDGE)
    dump(d/'bridge_sites.json',plan)
    dump(d/'bridge_match.json',dict(compare=tally,by_site=audit,remote_db=diff))
    print('roster',sha((d/'bridge_sites.json').read_bytes()))
    print(spots)
    print(tally)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    coordinates(p.parse_args().folder)
