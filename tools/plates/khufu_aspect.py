"""Image aspect of the same pixels in the TV clip, the PDF raster and the printed page.
Use khufu_register.py first. These are screen angles. No spatial calibration follows.
https://github.com/kravtsovd/giza-radar-check/issues/29#issuecomment-7693883652
"""
from khufu_maps import (P,INFO,Path,np,hashlib,ROOT,pdf,ArgumentParser,json,decode,sample,cv2)
from khufu_register import SIDE

# the PDF page may further resize the already resampled raster.
def main(src,frames,out):
    assert hashlib.sha256(src.read_bytes()).hexdigest()==P['sha256']
    f=ROOT/'khufu_register.json'
    parent=json.loads(f.read_text())
    result=dict(paper=P['sha256'],source=parent['video'],fit_hash=hashlib.sha256(f.read_bytes()).hexdigest(),
                note='Angles in display space. Horizontal stretch relative to vertical, independent of a global size change. The published fields can be related by resizing, reflection and labeling. Different labels on a shared texture are not independent terrain measurements.')
    with pdf.open(src) as doc:
        for t,figure,page in [(820,24,24),(920,42,31),(980,47,34),(1010,37,28)]:
            r=next(z for z in parent['tests'][str(t)]['rows'] if z['figure']==figure)
            assert r['passing'] and not r['flip'] and not r['turns_ccw']
            s=INFO['figures'][figure-1]
            a=sample(doc,figure)
            pix=doc[page-1].get_image_rects(s['xref'])
            assert len(pix)==1
            x,y,u,v=P['bounds_xyxy_exclusive'][str(figure)]
            l,k,m,n=parent['boxes'][str(t)]
            aspect=(u-x)/(v-y)
            pg=aspect*pix[0].width*a.shape[0]/(pix[0].height*a.shape[1])
            d,e,g,h=r['edge_offsets_xy'][0]
            vid=(m-l)/(n-k)*(SIDE+h-g)/(SIDE+e-d)
            row=dict(figure=figure,page=page,raster=aspect,print_aspect=pg,tv_common=vid,
                     tv_per_raster=vid/aspect,tv_per_print=vid/pg,
                     tv_if_raster_45_degrees=float(np.degrees(np.arctan(aspect/vid))),
                     any_limit=bool(max(abs(p)for p in (d,e,g,h))>=4.))
            result[str(t)]=row
            if t!=820:continue
            img=frames/f'{t:06d}.jpg'
            assert hashlib.sha256(img.read_bytes()).hexdigest()==parent['frames'][str(t)]
            film=cv2.cvtColor(cv2.imread(str(img)),cv2.COLOR_BGR2RGB)[k:n,l:m]
            panels=[a[y:v,x:u],film]
            row['ridge']=[]
            row['marks']=[]
            row['windows']=[[.52,.11,.63,.26],[.86,.55,.99,.92]]
            for panel in panels:
                z=decode(panel)
                H,W=z.shape
                xx=np.arange(int(W*.53),int(W*.92))
                yy=np.arange(int(H*.775))
                q=z[np.ix_(yy,xx)]
                angles=[]
                for cut in [.55,.65,.75]:
                    mass=np.maximum(q-cut,0.)**2
                    ok=mass.sum(0)>0
                    centroid=(yy[:,None]*mass[:,ok]).sum(0)/mass[:,ok].sum(0)
                    fit=np.polyfit(xx[ok],centroid,1)
                    angles.append(dict(floor=cut,columns=int(ok.sum()),eligible=len(xx),
                                      apparent_degrees=float(np.degrees(np.arctan(fit[0]))),
                                      median_error_px=float(np.median(abs(centroid-np.polyval(fit,xx[ok]))))))
                row['ridge'].append(angles)
                pts=[]
                for x0,y0,x1,y1 in row['windows']:
                    rx,ry=round(x0*W),round(y0*H)
                    hot=np.maximum(z[ry:round(y1*H),rx:round(x1*W)]-.8,0.)
                    j,i=np.indices(hot.shape)
                    pts.append([float(rx+(i*hot).sum()/hot.sum()),float(ry+(j*hot).sum()/hot.sum())])
                dx,dy=np.diff(pts,axis=0)[0]
                row['marks'].append(dict(endpoints=pts,screen_angle=float(np.degrees(np.arctan2(dy,dx)))))
            raster,tv=row['marks']
            row['expected_from_raster']=float(np.degrees(np.arctan(np.tan(np.radians(raster['screen_angle']))*aspect/vid)))
            print('marks',raster,tv,'predicted',row['expected_from_raster'])
    out.write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    for k,v in result.items():
        if k.isdecimal():print(k,[round(v[j],4)for j in ('tv_per_raster','tv_per_print','tv_if_raster_45_degrees')],v['any_limit'])
    print('ridge',[[[r['columns'],round(r['apparent_degrees'],3)]for r in a]for a in result['820']['ridge']])

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for name in ('src','frames','out'):p.add_argument(name,type=Path)
    main(**vars(p.parse_args()))
