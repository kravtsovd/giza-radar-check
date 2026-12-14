"""Repeat signs around the reference point and across the full Hartelbrug image."""
# use both range and cross-range offsets to tell a reflection from an arbitrary constant shift.
from rotor_sign import scene,peaks,FILE,SHAPE,look,raw_view,A,R,Path,r,np,fft,ArgumentParser,json
from native import core
def get(folder):
    st,src=scene(folder)
    f=folder/FILE.split('/')[-1]
    g=f.with_name(f.stem+'_extended.json')
    if not g.is_file():g.write_bytes((folder/'hartel_slc.json').read_bytes())
    assert r.sha(g)==src['slc_hash']
    sc=core.Scene(f)
    st['sc']=sc
    return st,src
def makegrid(st,coords):
    sc=st['sc']
    g=sc.g
    mid=g['scene_reference_point_row_col'][::-1]
    centers=np.rint(np.array(coords)/np.array([g['col_sample_spacing'],g['row_sample_spacing']])+mid).astype(int)
    return dict(sites=list(range(len(centers))),rc=centers,
                r=(centers[:,1,None]-mid[1]+R)*g['row_sample_spacing'],
                a=(centers[:,0,None]-mid[0]+A)*g['col_sample_spacing'])
def run(folder,proof):
    st,src=get(folder)
    sc=st['sc']
    coords=[[0,0],[0,300],[500,0],[0,-500],[-900,0],[1000,1000],[-1500,-1000],[-1630,-1500]]
    grid=makegrid(st,coords)
    now=[]
    for angle in [0.]:
        ph,detail=raw_view(st,grid,angle)
        pairs=[]
        for i,center in enumerate(grid['rc']):
            patch=sc.read(center-np.array(SHAPE)//2,SHAPE)
            spec=fft.fft2(patch,workers=1)
            for sign in [1,-1]:
                img=look(sc,center,angle,sign,image=spec)
                for path,w in zip([1,-1],ph[:,i]):
                    data=peaks(img,w if sign==path else w.conj())
                    pairs.append(dict(i=i,slc=sign,path=path,**data))
            q=max(pairs[-4:],key=lambda t:t['near'])
            print(coords[i],q['slc'],q['path'],q['near_offset'],[round(b['near'],3) for b in pairs[-4:]])
        now.append(dict(angle=angle,raw=detail,comparisons=pairs))
    sc.f.close()
    r.save(proof/'rotor_sign_field.json',dict(source=src,sample_positions_m=coords,readings=now))
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('proof',type=Path)
    a=p.parse_args()
    run(a.folder,a.proof)

