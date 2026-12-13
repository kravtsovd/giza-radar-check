"""Matched point follow-up. See rf_plan.json for criteria and sources."""
from rf_models import (np,Path,HERE,SHAKER,PLAN,support,REGISTRY,x50,read,meta,echo2,TEST,
    COORD,INDICES,ICE_SHAPE,GLO_SHAPE,glasgow_plane,ice_clock,ice_plane,synth,field_spectra)
from rf_fit import score,bank,ranking
import argparse,json

def stamp():
    assert support.digest(HERE/'rf_plan.json')==PLAN
    return dict(registry=REGISTRY,plan=PLAN,files={name:support.digest(base/name) for base,files in (
        (HERE,['rf_run.py','rf_models.py','rf_fit.py','rf_support.py','x50.py','fixed_geometry.json','design.json']),
        (SHAKER,['echo2.py','echo.py','fetch.py','sources.json','echo_plan.json'])) for name in files},
        columns=['beta','phase_deg','gain_real','gain_imag','train','low','high','pooled','low_dot_real','low_dot_imag','high_dot_real','high_dot_imag'])

def save(dst,table):
    with dst.open('x') as f:json.dump(table,f,separators=(',',':'),allow_nan=False);f.write('\n')
    print('saved',dst.name,support.digest(dst),flush=True)

def local(block):
    a,b=np.array(block.shape)//2
    central=abs(block[a-32:a+33,b-32:b+33])**2
    assert central.shape==(65,65)
    return float(central.mean()),float(10*np.log10(max(central[32,32],1.e-30)/central.mean()))

def drive(d,q,sources):
    i=q['trial']
    src=sources[i]
    source=read(d/f't{i}.json')
    raw=d/f't{i}.npy'
    xml=d/f't{i}.xml'
    assert support.digest(raw)==source['chip_sha256'] and support.digest(xml)==src['xml_sha256']
    image=np.load(raw,allow_pickle=False)
    z=meta(xml.read_bytes())
    ref=np.array(src['candidate_row_col'])-source['origin']
    pts=echo2.sites(image,ref,z)
    g=echo2.layout(z,q)
    p=glasgow_plane(z,g)
    kernels=bank(p)
    rr,aa=np.array(GLO_SHAPE)//2
    chips=np.stack([image[r-rr:r+rr+1,a-aa:a+aa+1] for r,a in pts]).astype(complex)
    meta0=[dict(global_rc=(pt+source['origin']).tolist(),power_dB=local(b)[1])
               for pt,b in zip(pts,chips)]
    data=field_spectra(chips,p)
    records,n,qa=score(data,p,kernels,meta0,True)
    return dict(trial=i,source=source['chip_sha256'],metadata=src['xml_sha256'],samples=n,fit_check=qa,
                rates=p['rates'].tolist(),records=records,summary=ranking(records))

def ice(sc):
    # use the same support for every alternative. Shifting the orbit window to improve an edge score would leak held-out data.
    g=ice_clock(sc)
    p=ice_plane(g)
    kernels=bank(p)
    additions=synth(g)
    table=[]
    simulated=[]
    for ofs in COORD.tolist():
        blocks=[]
        meta0=[]
        for i in INDICES.tolist():
            block,pos=support.tile(sc,ofs,ICE_SHAPE[1],ICE_SHAPE[0],i)
            field=block.T
            mean,ratio=local(field)
            blocks.append(field)
            meta0.append(dict(index=i,pixel=pos,power_dB=ratio))
            if i==TEST:
                base=field
                ref=mean
        for k,value in additions.items():
            for level in (10,20,30):
                h=base+np.sqrt(ref*10**(level/10))*value
                blocks.append(h)
                meta0.append(dict(index=TEST,added=k,level=level,power_dB=local(h)[1]))
        y=field_spectra(np.stack(blocks),p)
        nrow=len(INDICES)
        where=(TEST-INDICES[0]).item()
        order=[where,*[k for k in range(len(blocks)) if k!=where]]
        tmp,n,qa=score(y[order],p,kernels,[meta0[k] for k in order],ofs==0)
        rows=[tmp[j] for j in np.argsort(order)[:nrow]]
        best=max(rows,key=lambda r:r['score'])
        table.append(dict(shift=ofs,records=rows,selected=best['index'],fit_check=qa))
        simulated.append(dict(shift=ofs,records=tmp[nrow:]))
        print('strip',ofs,len(rows),len(tmp[nrow:]),round(qa,15),flush=True)
    compare=[max(r['records'],key=lambda a:a['score']) for r in table]
    point=[r['records'][where] for r in table]
    counts={k:{str(level):sum(row['call'] for d in simulated for row in d['records']
                if row['added']==k and row['level']==level) for level in (10,20,30)} for k in additions}
    passed=counts['motion']['30']>=30 and max(counts[k]['30'] for k in ('point','fixed'))<=1
    common=dict(scene=support.stamp(),orbit_support=g['support'],samples=n,rates=p['rates'].tolist())
    return (dict(common,strips=table,fixed=ranking(point),best=ranking(compare)),
            dict(common,strips=simulated,summary=counts,passes=passed))

def main(args):
    source=stamp()
    trials=read(SHAKER/'echo_plan.json')['tests']
    original={x['test']:x for x in read(SHAKER/'sources.json')['scenes']}
    destination=args.out
    destination.mkdir(exist_ok=True)
    for trial in trials:
        file=destination/('drive%d.json'%trial['trial'])
        if file.exists():
            assert source==read(file)['source_stamp']
            print('cached',file.name)
            continue
        got=drive(args.shaker,trial,original)
        print('calibration',trial['trial'],got['summary'],got['fit_check'],flush=True)
        assert source==stamp()
        save(file,dict(got,source_stamp=source))
    if args.drives:return
    sc=x50.scene(args.iceye,True)
    try:field,added=ice(sc)
    finally:sc.f.close()
    assert source==stamp()
    print(field['fixed'],field['best'],added['summary'],flush=True)
    for obj,name in [(added,'added'),(field,'field')]:
        save(destination/(name+'.json'),dict(obj,source_stamp=source))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shaker',required=True,type=Path)
    p.add_argument('--iceye',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--drives',action='store_true')
    main(p.parse_args())
