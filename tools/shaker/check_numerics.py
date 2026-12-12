"""Test the reported arrays with a second arithmetic path. Apple Accelerate sometimes raises floating-point flags on finite inputs."""
# compare the complete outputs without relying on GEMM warnings or suppressing them.
from assess import HERE,Path,sha,np,read,dump,argparse,main

def delta(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        return max([0.,*[delta(a[k],b[k]) for k in a if k!='assessment_sha256']])
    if isinstance(a,list):
        assert len(a)==len(b)
        return max([0.,*[delta(u,v) for u,v in zip(a,b)]])
    if isinstance(a,(float,int)):
        assert np.isfinite(a) and np.isfinite(b)
        return abs(a-b)
    assert a==b
    return 0.

def check_direct(d):
    from scipy.linalg import solve_triangular
    import king_recheck as king
    import assess
    max_diff={}
    for i in [2,3,5,8,9]:
        with np.load(d/f'shaker{i}.npz',allow_pickle=False) as z:
            t=z['adjacent_times']
            x=king.complex_shift(z['registration_shift'],z['spacing'])
        y,r=king.reference_residual(x[:,:33],x[:,33:])
        L=king.factor(r,.25)
        k=2j*np.pi*t
        a=king.whiten(king.centered(np.exp(k[:,None]*assess.GRID)),L)
        w=king.whiten(king.centered(y),L)
        num=np.abs(np.einsum('tk,tp->kp',a.conj(),w,optimize=False))**2
        v=num/(np.sum(abs(a)**2,axis=0)[:,None]*np.sum(abs(w)**2,axis=0))
        assert np.isfinite(v).all()
        ix=np.where(assess.GRID==2)[0].item()
        a0=read(d/'shaker_profiles.json')[str(i)]['positive']
        b0=read(d/'shaker_results.json')['tests'][[2,3,5,8,9].index(i)]['main']
        assert (assess.GRID[v.argmax(0)]==np.array([b0['peak_hz'],*b0['peer_peaks']])).all()
        max_diff[i]=float(max(abs(v[:,0]-a0).max(),abs(v[ix]-[b0['score_2hz'],*b0['peer_2hz']]).max()))
        assert max_diff[i]<1e-9
    return max_diff

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--reference',type=Path)
    x=p.parse_args()
    z=check_direct(x.folder)
    if x.reference:
        for prefix in ('shaker_profiles.json','shaker_results.json'):
            z[prefix]=delta(read(x.folder/prefix),read(x.reference/prefix))
            assert z[prefix]<1e-8
    print(z)
    dump(x.folder/'arithmetic.json',z)

