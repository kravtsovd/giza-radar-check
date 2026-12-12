"""Check contour positions and paired comparisons in the public Figure 24 package.

See paired_plan.json. Geometric inputs and measurements only, never code, are
read from the ZIP. Every valid integration pixel in a triple must contribute
to all three averages for that position. Limited support is reported.
"""
from paired import pack,source,np,json,product,digest,HERE,Path,argparse
from scipy.ndimage import map_coordinates

NAMES=['Re','Regina','Galleria','Sotterranea']
SHIFT=[(0,0)]+[ij for ij in product(range(-8,9,4),repeat=2) if ij!=(0,0)]
SMALL=list(product((-2,0,2),repeat=2))


def interior(vertices):
    # the four supplied shapes are convex. Omit points on the edge.
    a=np.asarray(vertices)
    lo,hi=a.min(axis=0),a.max(axis=0)
    y,x=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
    inside=np.ones_like(x,dtype=bool)
    for (u,v),(p,q) in zip(a,np.roll(a,-1,axis=0)):
        inside &= (p-u)*(y-v)>(q-v)*(x-u)
    assert inside.any()
    return x[inside],y[inside]


def extract(field,x,y,shifts,sx,sy):
    out=[]
    for i,j in shifts:
        grid=np.vstack([map_coordinates(field,[y+(j+h)*sy,x+i*sx],order=1,cval=np.nan,mode='constant',prefilter=False)
                        for h in (0,-8,8)])
        mask=np.isfinite(grid).all(0)
        if not mask.any():
            out.append((np.nan,np.nan,np.nan,np.nan,0.))
            continue
        u,v,w=grid[:,mask].mean(axis=1)
        out.append((u,v,w,u-(v+w)/2,mask.mean()))
    return np.array(out)


def summary(values):
    y=values[:,3]
    pool=y[1:][np.isfinite(y[1:])]
    return dict(inside_above_below=values[0,:3].tolist(),contrast=float(y[0]),coverage=float(values[0,-1]),copies=len(pool),
                darker_or_equal=int(sum(pool<=y[0])),below_both=bool(values[0,0]<min(values[0,1:3])),
                contrasts=[float(x) if np.isfinite(x) else None for x in y])


def joint(series):
    values=np.array(series)
    complete=np.isfinite(values).all(axis=0)
    assert complete[0]
    a=values[:,complete]
    avg=a.mean(axis=0)
    count=(a<0).sum(axis=0)
    return dict(complete_displacements=int(complete.sum()-1),observed_mean=float(avg[0]),copies_at_least_as_negative=int(sum(avg[1:]<=avg[0])),
                observed_dark=int(count[0]),copies_at_least_as_many_negative=int(sum(count[1:]>=count[0])),
                all_four_negative=int(sum(count==4)),mean_over_displacements=avg.tolist(),negative_count=count.tolist())


def check(data):
    mixed=data['ritagli']['misti']['24']
    x0,y0,sx,sy=data['registro']['sovrapposte']['24']['x0_y0_sx_sy']
    raw,integrated=data['campo24'],data['integrata']
    fields={'integrata':integrated['v'].astype(float),'pdf':np.where(raw['valido'],raw['v'].astype(float),np.nan)}
    tables={k:[] for k in fields}
    result={}
    for name in NAMES:
        px,py=interior(data['poligoni']['24'][name])
        x,y=x0+sx*(px-mixed[0]),y0+sy*(py-mixed[1])
        scale_x,scale_y=sx*5.48,sy*5.48
        row=result[name]=dict(samples=len(x),mapped_mean_xy_px=[float(x.mean()),float(y.mean())],
                              without_crop_y_px=float(y.mean()+mixed[1]*sy),omitted_offset_m=mixed[1]/5.48)
        for label,arr in fields.items():
            reported=next(r for r in data['vani'] if r['sagoma']=='disegno' and r['nome']==name and r['campo']==label)
            base=extract(arr,x,y,SHIFT,scale_x,scale_y)
            diag=extract(arr,x,y,SMALL,scale_x,scale_y)
            res=row[label]=summary(base)
            if base[0,4]>0:tables[label].append(base[:,3])
            res['small_range']=[float(np.nanmin(diag[:,3])),float(np.nanmax(diag[:,3]))]
            errors={'x':float(x.mean()),'y':float(y.mean()),'differenza':res['contrast'],'copertura':res['coverage'],
                    'minimo_2m':res['small_range'][0],'massimo_2m':res['small_range'][1],
                    'copie_piu_scure':res['darker_or_equal'],'n_copie':res['copies']}
            res['errors']={k:float(v-float(reported[k])) for k,v in errors.items()}
            print(name,label,round(res['contrast'],5),res['darker_or_equal'],res['copies'],round(res['coverage'],3),max(abs(v) for v in res['errors'].values()),flush=True)
    return dict(entries=result,joint={k:joint(a) for k,a in tables.items()},shifts_m=SHIFT,scale_px_m=[scale_x,scale_y],
                y_correction_pixels=mixed[1]*sy,meaning='The stored polygons use the whole image. Subtract the top left of the mixed panel before applying the registration. The label positions alone do not define a vertical datum.',
                caveats=['Pixels from enlarged figures or video fill masked cells in the integrated field. These are views of related content.',
                         'The 24 translations are close, dependent alternatives. Counts do not have a false positive rate interpretation.',
                         'Only the four drawings with numeric polygons are reconstructed. No external Petrie mapping or separate TV-only crop is assumed.'])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--package',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args()
    out=check(pack(args.package))
    out.update(plan=source()[0],script=digest(Path(__file__)),source_reader=digest(HERE/'paired.py'))
    for k in out['joint']:print(k,{t:r for t,r in out['joint'][k].items() if not isinstance(r,list)})
    for record in out['entries'].values():
        for tag in ['integrata','pdf']:
            assert all(abs(v)<1.e-6 for v in record[tag]['errors'].values())
    args.out.write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')

if __name__=='__main__':
    main()

