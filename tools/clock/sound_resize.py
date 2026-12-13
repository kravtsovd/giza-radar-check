"""Independent interpolation probe for https://www.harmonicsar.com/HarmonicSAR/Sound_1.wav.
No replica waveform is shipped. Supply the source WAV. A cubic fit and a separate Hermite calculation check the PCM bytes.
"""
# a rounded sample gives an interval rather than an exact real-valued measurement.
from sound import pcm, digest, H, Path, sys, json, np, FREQ
from scipy.sparse import coo_matrix, hstack, vstack
from scipy.sparse.linalg import spsolve
from scipy.optimize import linprog
def operator(n,m,version='cubic',pad='symmetric'):
    xx=(np.arange(m)+.5)*n/m-.5
    j=np.floor(xx).astype(int)
    x=xx-j
    idx=j[None,:]+np.arange(-1,3)[:,None]
    if pad=='symmetric':idx=np.where(idx<0,-idx-1,np.where(idx>=n,2*n-1-idx,idx))
    elif pad=='edge':idx=idx.clip(0,n-1)
    elif pad=='mirror':idx=np.where(idx<0,-idx,np.where(idx>=n,2*n-2-idx,idx))
    elif pad=='loop':idx=idx%n
    else:raise ValueError(pad)
    w=np.stack([-.5*x*(1-x)**2,1.-x*x*(2.5-1.5*x),x*(.5+x*(2.-1.5*x)),-.5*x*x*(1.-x)])
    if version=='linear':
        w[0]*=0;w[1]=1-x;w[2]=x;w[3]*=0
    assert np.max(abs(w.sum(axis=0)-1))<1e-12
    row=np.tile(np.arange(m),4)
    return coo_matrix((w.ravel(),(row,idx.ravel())),shape=(m,n)).tocsr()
def manual(x,m):
    # Avoid the matrix, coordinate and cubic code paths above. Integer division fixes the interval before interpolation.
    vals=[]
    z=np.pad(x,2,mode='symmetric')
    for i in range(m):
        j,d=divmod((2*i+1)*len(x)-m,2*m)
        a,b,c,e=z[j+1:j+5]
        t=d/(2*m)
        left=(c-a)/2;right=(e-b)/2
        vals.append(b+(c-b)*(3-2*t)*t*t+t*(1-t)*(left*(1-t)-right*t))
    return np.array(vals)
def ls(A,y):
    return spsolve((A.T@A).tocsc(),A.T@y)
def stats(r):
    return dict(rms=float(np.sqrt(np.mean(r*r))),peak=float(max(abs(r))),
        under_half=int((abs(r)<.5).sum()),n=len(r),under_one=int((abs(r)<1.).sum()))
def minimize_max(A,y):
    n=A.shape[1]
    p=ls(A,y)
    res=y-A@p
    M=hstack([vstack((A,-A)),-np.ones((2*len(y),1))]).tocsr()
    ans=linprog(np.r_[np.zeros(n),1.],A_ub=M,b_ub=np.r_[res,-res],bounds=[(None,None)]*n+[(0,None)],method='highs-ds')
    assert ans.success,ans.message
    return p+ans.x[:-1],ans.fun
def diagnostics(x):
    R=np.abs(np.fft.rfft(x-x.mean()))**2
    peak=int(np.argmax(R))
    return dict(latent_length=len(x),mean=float(x.mean()),std=float(x.std()),peak_bin=peak,
        cycles_per_point=float(peak/len(x)),conditional_hz_if_original_rate_equals_pcm=peak*1189./len(x),
        conditional_hz_if_original_duration_equals_loop=peak*1189./10000.,
        highest_12_bins=[int(i) for i in np.argsort(-R)[:12]],peak_share=float(R[peak]/R.sum()),
        latent_unconstrained_integer_rms=float(np.sqrt(np.mean((x-np.rint(x))**2))))
def run(file):
    fs,y,meta=pcm(file)
    n=1189;m=len(y)
    alternatives={}
    for k in (1187,1188,1189,1190,1191):
        for ker,pad in [('cubic','symmetric')]+([('linear','symmetric'),('cubic','mirror'),('cubic','edge'),('cubic','loop')] if k==n else []):
            A=operator(k,m,ker,pad)
            v=ls(A,y)
            z=stats(A@v-y)
            # If any vector rounded exactly, the least-squares RMS could be no greater than half a code unit.
            z['rms_proves_exclusion']=z['rms']>.5
            alternatives[f'{k}_{ker}_{pad}']=z
    A=operator(n,m)
    qa=[]
    for k in (0,1):
        test=np.arange(k,m,2);train=np.arange(1-k,m,2)
        v=ls(A[train],y[train])
        qa.append(dict(test_parity=k,train=stats(A[train]@v-y[train]),test=stats(A[test]@v-y[test])))
    v,a=minimize_max(A,y)
    z=manual(v,m)
    error=stats(z-y)
    peak_diff=float(np.max(abs(z-A@v)))
    assert peak_diff<1.e-7 and error['peak']<.5
    raw=np.rint(z).astype('<i2').tobytes()
    assert digest(raw)==meta['tiling_sha256'][0]
    # Select the observation nearest each knot. Strict diagonal dominance bounds separation of ANY two compatible vectors.
    k=np.rint((np.arange(n)+.5)*m/n-.5).astype(int)
    B=A[k]
    sl=2*abs(B.diagonal())-np.asarray(abs(B).sum(axis=1)).ravel()
    assert sl.min()>0.
    bound=float(1/sl.min())
    # Independent feasibility check for integer input values using an enclosing box and linear interval propagation.
    lo=np.ceil(v-bound);hi=np.floor(v+bound)
    impossible=0
    for j in k:
        w=A[j];p=w.indices;t=w.data
        mn=float(np.minimum(t*lo[p],t*hi[p]).sum());mx=float(np.maximum(t*lo[p],t*hi[p]).sum())
        if mn>y[j]+.5 or mx<y[j]-.5:impossible+=1
    # An integer input on the same PCM scale is more restrictive. Shrink the allowed integer intervals by each linear inequality.
    int_result='undetermined'
    checked=0
    for j in range(m):
        w=A[j];p=w.indices;t=w.data
        nz=abs(t)>1e-13
        t=t[nz];p=p[nz]
        amin=np.minimum(t*lo[p],t*hi[p]);amax=np.maximum(t*lo[p],t*hi[p])
        q1=(y[j]-.5000001-(amax.sum()-amax))/t
        q2=(y[j]+.5000001-(amin.sum()-amin))/t
        lo[p]=np.maximum(lo[p],np.ceil(np.minimum(q1,q2)-1e-6))
        hi[p]=np.minimum(hi[p],np.floor(np.maximum(q1,q2)+1e-6))
        checked+=1
        if np.any(hi[p]<lo[p]):
            int_result='infeasible for integer knots on the same count scale'
            break
    result=dict(source=meta,integer_knots=int_result,integer_rows_checked=checked,method='1189 knots. Output coordinate (i+0.5) 1189/10000 - 0.5. Cubic Hermite, central difference tangent. Reflect indices across pixel edges. Round to nearest. Tile three times.',
     alternative_centered_models=alternatives,odd_even_diagnostic=qa,
     minimax=float(a),manual=error,manual_vs_matrix_peak=peak_diff,sha256_one_roundtrip=digest(raw),
     byte_matches=sum(a==b for a,b in zip(raw,y.astype('<i2').tobytes())),pcm_codes_matching_all=int(np.sum(np.rint(z)==y)*3),
     min_diagonal_margin=float(sl.min()),maximum_pairwise_input_difference_bound_lsb=bound,
     near_knot_constraints_excluding_integers_by_box=impossible,latent=diagnostics(v),
     limit='The controls were compared after inspecting the file. The parity test checks interpolation from a subset, not a new recording. The fit does not identify software, source clock, physical unit or location.')
    Path('resize.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    for k,z in alternatives.items():print(k,z['rms'],z['peak'])
    print('test',qa,'roundtrip',error,peak_diff,bound,impossible,flush=True)
    print(result['latent'])
if __name__=='__main__':run(Path(sys.argv[1]))
