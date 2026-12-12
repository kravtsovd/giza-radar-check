"""Same-show stress test of display.py. See same_show_plan.json for source times and questions."""
from display import HERE,ArgumentParser,Path,sha,unpack,json,textures,crop,palette,convert,screen,one_path,align,np
from scipy.ndimage import map_coordinates
import cv2
from PIL import Image
cv2.setNumThreads(1)
file=HERE/'same_show_plan.json'
P=json.loads(file.read_bytes())
assert sha(file)=='dea7bf90707c3648ded6eb943fb44e46c78679f6da1ace17474bf0045bffb322'
def anchors(fields,p,ix):
    # the physical issue is the ordering of the labels. Allow arbitrary offset and five local vertical scales.
    side=400
    def samples(img,rows,cols):
        return map_coordinates(img,np.array(np.broadcast_arrays(rows[:,None]*(img.shape[0]-1),cols[None,:]*(img.shape[1]-1))),order=1).astype('float32')
    rgb,rendered=fields
    rb=p['composite']
    cb=p['rendered']
    ys=p['ticks']['rgb'][1]
    y0=convert(ys,rb)
    yl=convert(p['glyph_ranges']['y650'][1],rb)
    yh=convert(p['glyph_ranges']['y600'][0],cb)
    scales=[.8,.9,1.,1.1,1.2]
    vert=72
    def point(stack,slice_):
        q=np.array(stack,dtype=np.float64)
        q[~slice_,:]=-2.
        i,j,k=np.unravel_index(q.argmax(),q.shape)
        ty=y0+(j-vert)/side
        return dict(value=float(q[i,j,k]),scale=scales[i],change=[int(k-20),int(j-vert)],rgb_label_screen_y_in_color=screen(ty,cb),
                    rgb_label_bottom_in_color=screen(ty+scales[i]*(yl-y0),cb),
                    margin_px=screen(yh,cb)-screen(ty+scales[i]*(yl-y0),cb))
    rows=[]
    for half in [24,40,60]:
        for name,left,right in [('all',20,380),('left',20,140),('mid',140,260),('right',260,380)]:
            patch=samples(rendered,y0+np.arange(-half-vert,half+vert+1)/side,np.arange(left-20,right+21)/side)
            scores=[]
            for magnification in scales:
                loc=samples(rgb,y0+np.arange(-half,half+1)/side/magnification,np.arange(left,right+1)/side)
                scores.append(cv2.matchTemplate(patch,loc,cv2.TM_CCOEFF_NORMED))
            feasible=y0+np.arange(-vert,vert+1)[None,:]/side+np.array(scales)[:,None]*(yl-y0)>=yh
            assert np.isfinite(scores).all() and feasible.any()
            loose=point(scores,np.ones_like(feasible))
            bound=point(scores,feasible)
            rows.append(dict(field=ix,width=name,halfheight=half/side,free=loose,ordered=bound,advantage=loose['value']-bound['value']))
    return rows
def panels(p,images):
    x=crop(images[p['rgb']],p['composite'])
    rgb=textures(x.mean(2)/255.)
    view=images[p['color']]
    a,_=palette(view,p['rendered'],p['bar'])
    s=crop(view,p['rendered'])
    b=textures((s[:,:,0]-s[:,:,2])/255.)
    return rgb,a,b
def run(args):
    images={}
    for k,(t,digest) in P['sources'].items():
        path=getattr(args,k)
        if sha(path)!=digest:raise ValueError(k+' source changed')
        im=Image.open(path)
        assert im.size==(1920,1080)
        images[k]=np.asarray(im.convert('RGB'),float)
    sites=['Khafre','Menkaure']
    data={k:panels(P[k],images)for k in sites}
    doc=dict(plan=sha(file),code=sha(Path(__file__)),display_library=sha(HERE/'display.py'),relabel_library=sha(HERE/'relabel.py'),sites={})
    for i,site in enumerate(sites):
        p=P[site]
        rgb,a,b=data[site]
        other=data[sites[1-i]][0]
        out={}
        for ix,panel in [('palette',a),('red_blue',b)]:
            r=align(panel,rgb)
            comp=align(panel,other)
            r['opposite']=comp['lower']['texture']
            r['passes']=bool(r['lower']['texture']>max(.35,r['opposite'],*r['lower']['controls'].values()))
            route=one_path(p,{'color_rgb':r},'direct')
            loose=anchors((rgb[1],panel[1]),p,ix)
            all_columns=[row for row in loose if row['width']=='all']
            main=route['centers']['rgb_labels_as_color_m'][1]
            u=p['ticks']['rendered'];v=p['ticks']['rgb']
            normalized=lambda q,box:float(convert(q,box))
            rank_gap=normalized(p['glyph_ranges']['y600'][0],p['rendered'])-normalized(p['glyph_ranges']['y650'][1],p['composite'])
            nominal_gap=normalized(u[1],p['rendered'])-normalized(v[1],p['composite'])
            out[ix]=dict(alignment=r,transfer=route,local=loose,nominal_normalized_gap=nominal_gap,
                        full_glyph_normalized_gap=rank_gap,min_all_margin_px=min(row['free']['margin_px'] for row in all_columns))
            print(site,ix,r['passes'],round(r['lower']['texture'],5),round(main,3),
                ['%.3f vs %.3f (%+.2f)'%(row['free']['value'],row['ordered']['value'],row['free']['margin_px'])for row in all_columns])
        doc['sites'][site]=out
    args.out.write_text(json.dumps(doc,default=unpack,indent=1,allow_nan=False)+'\n')
    print(sha(args.out))
if __name__=='__main__':
    ap=ArgumentParser()
    for n in [*P['sources'],'out']:ap.add_argument('--'+n,type=Path,required=True)
    run(ap.parse_args())

