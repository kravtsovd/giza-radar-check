"""Follow up the native-grid comparison. Separate support from the plotted intensity texture.
https://github.com/kravtsovd/giza-radar-check/issues/8#issuecomment-7669593443
The original registration is fixed. These are post hoc diagnostics.
"""
from enlargements import PLAN,panels,independent_rgb,digest,checked_package,HERE,AXES,LABELS,readback,ArgumentParser,Path,json,np
from scipy.ndimage import map_coordinates


def records(actual,reference,mask,allowed,sx,sy,region):
    common=mask&allowed
    z=np.corrcoef(actual[region&common],reference[region&common])[0,1]
    rows={}
    for label,pick,use in (('own',actual,mask),('common',actual,common),('other',reference,common)):
        case={}
        for ax,s in enumerate((sy,sx)):
            item=readback(pick,use,ax,s,True)
            case[AXES[ax]]={k:item[k]['main'] for k in LABELS}
        rows[label]=case
    return dict(common=int(common.sum()),own=int(mask.sum()),held_r=float(z),
        held_pixels=int(np.sum(region&common)),scores=rows)


def sample(v,x,y):
    return map_coordinates(v.astype(float),[y,x],order=1,mode='constant',cval=0.)


def region(ims,k,d,original):
    # sample both directions. A match of the fields need not imply a match of their first differences.
    f=d['campo24']
    val=f['v']
    good=f['valido']
    actual,mask=independent_rgb(ims,original['crop'],int(k))
    x,y,sx,sy=original['transform']
    a,b,c,e=original['box']
    h,w=actual.shape
    j,i=np.indices((h,w))
    xx,yy=x+sx*i,y+sy*j
    held=(i/w>=.44)&(i/w<=.68)
    r=records(actual,sample(val,xx,yy),mask,sample(good,xx,yy)>.99,sx,sy,held)
    d0=abs(r['held_r']-original['fit_on_held_pixels'])
    assert d0<.001
    j,i=np.mgrid[b:e,a:c]
    u,t=(i-x)/sx,(j-y)/sy
    p=records(val[b:e,a:c],sample(actual,u,t),good[b:e,a:c],sample(mask,u,t)>.99,
              1.,1.,(u/w>=.44)&(u/w<=.68))
    for name,which in (('detail',r),('parent',p)):
        for axis in AXES:
            for center,item in which['scores']['own'][axis].items():
                assert original[name][axis]['results'][center]['main']==item
    return dict(detail=r,parent=p)


def report(args):
    src=HERE/'enlargements_results.json'
    d=checked_package(args.package)
    orig=json.loads(src.read_text())
    ims=panels(args.journal)
    assert digest(PLAN)==orig['plan'] and digest(args.journal)==orig['journal']
    groups={key:region(ims,key,d,area) for key,area in orig['areas'].items()}
    for label,row in groups.items():
        for m,group in row.items():
            print(label,m,round(group['held_r'],5),group['common'],[tuple(round(view[k][v]['mapped'],2) for k in AXES for v in LABELS) for view in group['scores'].values()])
    val=dict(source=digest(src),script=digest(Path(__file__)),order=['own image, own support',
          'own image, common support','other image resampled on this grid, common support'],
          support='Use bilinear interpolation with valid weight above 0.99. Each test field uses its own horizontal and vertical native spacing. Hold out the original vertical strip from 44 through 68 percent of the width.',regions=groups)
    args.out.write_text(json.dumps(val,allow_nan=False,separators=(',',':'))+'\n')
    print(digest(args.out))


if __name__=='__main__':
    parser=ArgumentParser()
    for key in ['journal','package','out']:parser.add_argument('--'+key,type=Path,required=True)
    report(parser.parse_args())

