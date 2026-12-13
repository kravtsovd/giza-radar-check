"""Static sample on two radar-bright lines of the bridge, outside the authors' selected rows.
Public image and selection references in bridge_plan.json and the marker positions from bridge_native.py.
"""
from bridge_signal import sites,Path,read,sha,dump,np,argparse
from bridge_sites import assemble,OFFSETS
from scipy.spatial import cKDTree
from scipy.ndimage import uniform_filter1d


def find_other(field,targets,origin):
    e=uniform_filter1d(field.astype(float)**2,size=7,axis=1)**.5
    mask=np.zeros(field.shape,bool)
    mask[12855-origin[0]:13510-origin[0],90:-90]=True
    mask[:,17380-origin[1]:18000-origin[1]]=False
    table=np.array(targets).reshape(-1,2)
    ty,tx=(table-origin).T
    feature=np.log(np.maximum(1.e-9,np.stack([e[ty,tx],field[ty,tx]],axis=1)))
    r,c=np.where(mask)
    tree=cKDTree(np.log(np.maximum(1.e-9,np.c_[e[r,c],field[r,c]])))
    order=np.argsort(-feature[:,0],kind='stable')
    coordinates=np.zeros((len(feature),len(OFFSETS),2),int)
    differences=np.zeros_like(coordinates,dtype=float)
    for k in order:
        for count in (512,8192,65536):
            delta,ids=tree.query(feature[k],k=count)
            use=ids[mask[r[ids],c[ids]]]
            if len(use)>140 or count==65536:break
        picked=[]
        for item in use:
            i,j=int(r[item]),int(c[item])
            if not mask[i,j]:continue
            mask[i-1:i+2,j-5:j+6]=False
            u=len(picked)
            picked.append(item)
            differences[k,u]=(np.log([e[i,j],field[i,j]])-feature[k])*20/np.log(10)
            coordinates[k,u]=origin+[i,j]
            if len(picked)==32:break
        assert len(picked)==32
    target_bright=feature*20/np.log(10)
    return coordinates.reshape(len(targets),2,32,2),differences.reshape(len(targets),2,32,2),target_bright.reshape(len(targets),2,2)


def build(d):
    # select by brightness on the two visible deck edges. No phase histories enter this step.
    f,nominal,_,base=assemble(d)
    prior=sites(d)
    assert all(np.array_equal(v,prior['nominal'][k]) for k,v in nominal.items())
    y=np.arange(96,527)
    keep=np.min(abs(np.array([v[0] for v in nominal.values()])[:,None]-(y+12919)),axis=0)>10
    y=y[keep]
    assert len(y)==222
    rows=y+12919
    center=np.rint(.55*y[:,None]+[25,46]).astype(int)+17508
    area=center[:,:,None,None]+np.r_[0,OFFSETS][None,None,:,None]+np.arange(-8,9)
    rr=np.broadcast_to(rows[:,None,None],area.shape[:-1])
    strength=f[rr[:,:,:,None]-base[0],area-base[1]]
    best=np.argmax(strength,axis=-1)
    col=np.take_along_axis(area,best[:,:,:,None],axis=-1)[:,:,:,0]
    primary=np.stack([rr,col],axis=-1)
    pool,diff,db=find_other(f,primary[:,:,0],base)
    print('shape',primary.shape,pool.shape)
    print('brightness thresholds',np.quantile(db[:,:,0],[.05,.5,.95]))
    both=abs(diff).max(axis=-1)
    print('pool within 3',np.sum(both<=3),both.size,'row all',np.sum(both.max(axis=(1,2))<=3),np.quantile(both,[.5,.9,.95,.99,1]))
    a=dict(visible=primary,other=pool,paper_rows=y)
    digest=sha(b''.join(a[k].astype('<i4').tobytes() for k in ('paper_rows','visible','other')))
    np.savez_compressed(d/'spatial.npz',**a,db=db,diff=diff)
    print(digest)
    dump(d/'spatial_id.json',dict(addresses=digest,within_3=int((both<=3).sum()),all_rows_within_3=int(np.sum(both.max(axis=(1,2))<=3)),
        max_error_db=float(both.max()),sampled_rows=y,anchors=primary[:,:,0],visible_shape=primary.shape,pool_shape=pool.shape))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    build(p.parse_args().folder)
