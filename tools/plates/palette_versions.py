"""Reconcile all four published fields with the same pixels from the journal.
Input package https://www.accadradinuovo.com/Lab/giza_sar/camere_dicembre/figura24_crop_outlines_offsets.zip
Source discussion https://www.accadradinuovo.com/Lab/giza_sar_verifica_en.html#confronto
Usage: python palette_versions.py PACKAGE JOURNAL [--full]
Take the JPEGs from the journal PDF in khufu_plan.json. No code from the ZIP is executed.
"""
# Isolate tree implementation from array masks and nearest-color costs.
from pathlib import Path
import io, sys, json, hashlib, zipfile
import numpy as np
import scipy
from scipy.spatial import cKDTree
from paired import digest, panels, independent_rgb, HERE, guides, binary_dilation
from palette_ties import palette, choices, evaluate, path, rgb256
from enlargements import readback

ZIP='7e8eaa1b7c83f761e30b10bd56787f762c1a63afaadd0d61a5c3974a22e5aec2'
EXTRA={
'campo25.npz':'70fc9600ad6443895ce116783ad3eeee5e3584be454de52b0306a7f5045d4c5b',
'campo26.npz':'824c6c0c1571bb1a72c199767e44a4cdbb14cadf9dc481908b604e79d7491ab1',
'campo27.npz':'92d4f8a54728426435926c4d2c8068042ccc2098003d93e9491c0e1eab9cac24',
'README_EN.md':'7da15a19803c9661e863a9e11a760d7ac5f4ff107fb4c00ce499286eee85c062'
}


def read(file):
    assert digest(file)==ZIP
    with zipfile.ZipFile(file) as z:
        pins=json.loads((HERE/'package24.json').read_bytes())['identical']|EXTRA
        names=[i.filename for i in z.infolist() if not i.is_dir()]
        assert len(names)==len(set(names)) and {k:hashlib.sha256(z.read(k)).hexdigest() for k in names}==pins
        rect=json.loads(z.read('ritagli.json'))['campi']
        sizes=json.loads(z.read('registro.json'))['dettagli']
        tables={}
        for k in (24,25,26,27):
            with np.load(io.BytesIO(z.read(f'campo{k}.npz')),allow_pickle=False) as f:
                data={j:f[j] for j in f.files}
            a,b,c,d=rect[str(k)]
            assert all(v.shape==(d-b,c-a) for v in data.values())
            assert [str(data[j].dtype) for j in ('v','valido','d')]==['float32','bool','float32']
            tables[k]=data
    return rect,sizes,tables


def verify(package,journal,full):
    rect,sizes,tables=read(package)
    im=panels(journal)
    padded=palette(im)
    raw=np.median(im[24][179:1084,2606:2633],axis=1)[::-1].copy()
    n=len(raw)-1
    output={}
    for k,data in tables.items():
        box=rect[str(k)]
        a,b,c,d=box
        rgb=im[k][b:d,a:c]
        val=data['v']
        mask=data['valido']
        old,old_mask=independent_rgb(im,box,k)
        # The independent code in code/campi.py pads only for 24. All four use the same 24b RGB strip.
        lut=padded if k==24 else raw
        distances,indices=cKDTree(lut).query(rgb,workers=1)
        got=(indices/n).astype('f')
        if k==24:
            m=old_mask
        else:
            y,x=np.indices(rgb.shape[:2])
            m=(x>=5)&(x<rgb.shape[1]-5)&(y>=5)&(y<rgb.shape[0]-5)&(distances<=30)
            if k==27:
                r,g,b=rgb.transpose(2,0,1)
                marks=(((r>200)&(g<90)&(x<640))&((b<100)))|((r>200)&(g>200)&(b<60)&(x<640))|((r>220)&(g>220)&(b>220))
                m&=~binary_dilation(marks,iterations=2)
        idx=np.rint(val*n).astype(int)
        assert np.array_equal((idx/n).astype('f'),val)
        assert np.array_equal(m,mask)
        dist=np.linalg.norm(rgb-lut[idx],axis=2)
        assert np.array_equal(dist.astype('f'),data['d']) and np.array_equal(dist,distances)
        old_dist,old_idx=cKDTree(padded).query(rgb,workers=1)
        assert np.array_equal(old,(old_idx/n).astype('f'))
        olddiff=old!=got
        both=mask&old_mask
        changed=val!=got
        item=dict(journal_rgb=rgb256(im[k]),raw_value_f32le=rgb256(val.astype('<f4')),mask_uint8=rgb256(mask.astype('u1')),
              decoded_f32le=rgb256(got.astype('<f4')),rows=list(val.shape),all=int(val.size),valid=int(mask.sum()),
              changed_all=int(changed.sum()),changed_valid=int((changed&mask).sum()),
              mask_difference=int((mask!=m).sum()),saved_cost_exact=True)
        item['crossed_padding']=dict(masks=int((mask!=old_mask).sum()),old_f32le=rgb256(old.astype('<f4')),
                                     changed_all=int(olddiff.sum()),changed_valid=int((olddiff&both).sum()),
                                     changed_distances_all=int((distances!=old_dist).sum()),
                                     changed_distances_valid=int(((distances!=old_dist)&both).sum()),
                                     changed_tie_only_valid=int((olddiff&(distances==old_dist)&both).sum()))
        output[k]=item
        if k==26:
            sy=sizes['26']['x0_y0_sx_sy'][3]
            item['crossed_padding']['path']=path(old,old_mask,sy)['intervals']
            item['paths']={kind:path(q,mask,sy)['intervals'] for kind,q in [('published',val),('decoded',got)]}
        if k==24:
            item['crop_lags']={kind:[q['vertical'][1] for q in evaluate(g,mask)] for kind,g in [('published',val),('decoded',got)]}
        if not full:continue
        cols,inv,t=choices(rgb,lut)
        assert np.array_equal(t['distance'][inv],dist) and np.array_equal(t['t'][inv],indices)
        ties=mask&(t['nt'][inv]>1)
        assert not np.any((t['nt'][inv]==1)&changed)
        item['tied_valid']=int(ties.sum())
        item['lowest_in_published']=int(((idx==t['lo'][inv])&ties).sum())
        item['highest_in_published']=int(((idx==t['hi'][inv])&ties).sum())
        item['leaf_tests']={}
        for leaf in [1,4,8,10,12,16,24,32,48,64,128,256,512,1024]:
            r,j=cKDTree(lut,leafsize=leaf).query(cols,workers=1)
            assert np.array_equal(r,t['distance'])
            item['leaf_tests'][leaf]=int(((idx!=j[inv])&mask).sum())
            if k==26:
                item.setdefault('leaf_first_switch_26',{})[leaf]=path((j[inv]/n).astype('f'),mask,sy)['intervals'][0]['end']
        fields={'published':val,**{q:(t[q][inv]/n).astype('f') for q in ('t','lo','hi','avg')}}
        for name,g in fields.items():
            if k==26:item['paths'][name]=path(g,mask,sy)['intervals']
            if k==24:item['crop_lags'][name]=[q['vertical'][1] for q in evaluate(g,mask)]
            sx,sy0=(1.,1.) if k==24 else sizes[str(k)]['x0_y0_sx_sy'][2:]
            results=[]
            for ax,scale in enumerate([sy0,sx]):
                rr=readback(g,mask,ax,scale,True)
                results.extend([rr[u]['main']['lag'] for u in ('global','per_transition')])
            item.setdefault('lags',{})[name]=results
    return dict(zip=ZIP,journal=digest(journal),code=digest(Path(__file__)),scipy=scipy.__version__,numpy=np.__version__,
                notes='Per field, lag order is vertical global, vertical per row, horizontal global, horizontal per column. Crop order follows palette_ties.evaluate. Padded reproduces the earlier local code. Raw in 25-27 follows the Lab. Leaf tests change one tree setting without changing any nearest RGB distance.',
                figures=output)


if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1]),Path(sys.argv[2]),'--full' in sys.argv),indent=1,allow_nan=False,default=lambda x:x.tolist()))

