"""Do the numbered yellow boxes keep their displayed depths? See khafre_labels_plan.json.
Provide extracted source frames with their recorded hashes. Run without --frames for the
independent arithmetic on the released picks. Video rights stay with the speakers.
"""
from pathlib import Path
from argparse import ArgumentParser
from itertools import product
import json
import numpy as np
from PIL import Image
from display import sha,unpack,textures,align,crop,convert,screen,direction,PLAN as PREVIOUS
HERE=Path(__file__).resolve().parent
RULE=HERE/'khafre_labels_plan.json'
assert sha(RULE)=='c87e855b82b08a7ce32ecb6ab0770e765d1fa7e29fe0f330d090064eb97c4893'
PLAN=json.loads(RULE.read_bytes())
MARKS=HERE/'khafre_tags.json'
TAGS=json.loads(MARKS.read_bytes())
PICKS=TAGS['first_alignment']['panels']
MEASUREMENT=json.loads((HERE/'display_results.json').read_bytes())
EARLY='x8QMW2i-iSA-4920.png'
CLEAN='6BBWf19RMAk-4164.png'
COLOR='6BBWf19RMAk-4107.png'
LATE='wH792ihvbhk-8897.png'
TICKS=np.array([35.,252.,462.])
K=PREVIOUS['Khafre']
AXES=['b','c','d','e']
KH_EARLY=[[845,99,1075,405],[240,447,473,760],[548,446,777,762],[852,444,1078,762]]
MEN_EARLY=[[850,108,1084,413],[223,465,466,764],[534,464,777,761],[852,461,1093,758]]
MEN_LATE=[[1077,57,1234,248],[644,288,810,478],[857,286,1021,475],[1078,283,1240,472]]
K_RENDER=[475,303,681,607]
MODELS=[[130,205,794,697],[969,10,1663,539]]


def compare(a,pa,b,pb,how):
    def pic(im,r):
        u=crop(im,r)
        x=u.mean(2) if how=='grey' else (u[:,:,1] if how=='green' else u[:,:,0]-u[:,:,2])
        return textures(x/255.)
    z=align(pic(a,pa),pic(b,pb))
    u=z['lower']
    flips={k:y for k,y in u['controls'].items() if k.startswith('flip_')}
    return dict(from_box=pa,to_box=pb,field=how,transform=z['affine'],top_texture=z['upper'],
                lower_texture=u['texture'],lower_corr=u['pearson'],strongest_flip=max(flips.values()),
                strongest_shift_or_flip=max(u['controls'].values()),flips=flips,
                passes=bool(u['texture']>max(.35,max(flips.values()))))


def xy(pair,pts):
    src=np.array(pair['from_box'])
    dst=np.array(pair['to_box'])
    h=np.array(pair['transform'])
    frac=(np.array(pts)-src[:2])/(src[2:]-src[:2]-1.)
    return dst[:2]+((frac-.5)*h[:2]+.5+h[2:])*(dst[2:]-dst[:2]-1.)


def register(frames):
    cache={}
    def get(source):
        if source not in cache:
            cfg=PLAN['inputs'][source]
            f=frames/cfg.get('file',source)
            assert sha(f)==cfg['sha256'],f
            cache[source]=np.asarray(Image.open(f).convert('RGB'),np.float32)
        return cache[source]
    early=get(EARLY)
    late=get('tagged')
    r=compare(early,MODELS[0],late,MODELS[1],'grey')
    x=np.array([[482,619],[352,627]])
    y=np.array([next(z['badge_center_xy_px'] for z in t['model_observations'] if z.get('view')=='upper') for t in TAGS['tags'] if t['tag_id'] in (21,22)])
    pred=xy(r,x)
    err=np.linalg.norm(pred-y,axis=1)
    r.update(march_xy=x,spoleto_xy=y,predicted=pred,error=err,swapped_error=np.linalg.norm(pred-y[::-1],axis=1),
             both_within_seven=bool(np.all(err<=7)))
    pairs={}
    for j,n in enumerate(AXES):
        field='grey' if n=='b' else 'r-b'
        p=PICKS[n]
        r1=p['clean_plot']
        r2=p['tagged_plot']
        r3=K['composite'] if j==0 else K['channel'][j-1]
        pairs[n]=dict(early_to_tagged=compare(get('clean'),r1,late,r2,field),
                      tagged_to_earlier_clean=compare(late,r2,get('clean'),r1,field),
                      cosmic_to_clean=compare(get(CLEAN),KH_EARLY[j],get('clean'),r1,field),
                      clean_to_previous=compare(get('clean'),r1,get('repeat'),r3,field),
                      menkaure=compare(get('cosmic'),MEN_EARLY[j],get(LATE),MEN_LATE[j],field))
    t=compare(get(COLOR),K_RENDER,get('rendered'),K['rendered'],'r-b')
    bottom=xy(t,[[580,605]])[0][1]
    tick=K['ticks']['rendered']
    return dict(model=r,pairs=pairs,cosmic_color=t,
                cosmic_color_last_row_by_older_printed_0_600=600*(bottom-tick[0])/(tick[1]-tick[0]),
                scope='Slide edges, not a physical bottom. The last-row estimate extrapolates the two printed marks on an earlier display. No separate bottom mark is assumed.')


def variants(y,t):
    return np.array([1200.*(y-t[0])/(t[2]-t[0]),
                    650.*(y-t[0])/(t[1]-t[0]) if y<=t[1] else 650.+550.*(y-t[1])/(t[2]-t[1])])


def range_of_print(y,margin):
    L=PICKS['b']['clean_plot']
    vals=[]
    for i,j,k,u in product([-1,1],repeat=4):
        vals.extend(variants(y+u*(margin+.02*(L[3]-L[1])),TICKS+np.array([i,j,k])*6))
    return [min(vals),max(vals)]


def ruler():
    out={}
    pix=PICKS['b']['clean_plot']
    for row in TAGS['tags']:
        g={}
        for p in row['panel_observations']:
            n=p['panel']
            t=PICKS[n]
            x,y=p['leader_tip_xy_px']
            err=p['estimated_reading_error_px']
            yclean=t['tagged_top_left_to_clean_image_px'][1]+(y-t['tagged_plot'][1])*t['tagged_to_clean_xy_scale'][1]
            assert abs(yclean-p['mapped_to_clean_same_channel_xy_px'][1])<.1
            fy=convert(yclean,t['clean_plot'])
            uncertainty=p['mapped_coordinate_error_px'][1]/(t['clean_plot'][3]-t['clean_plot'][1]-1.)
            rec=dict(tagged_xy=[x,y],clean_y=yclean,display_fraction=fy,
                     pick_margin_fraction=uncertainty,allowed=uncertainty+.02)
            if n=='b':
                rec.update(metres_ends_and_piecewise=variants(yclean,TICKS),stress_range=range_of_print(yclean,p['mapped_coordinate_error_px'][1]))
            else:
                rec.update(printed_pixel_approx=fy*3100.,printed_pixel_note='First-order comparison only. See registered transfer for calibrated index.')
            g[n]=rec
        if len(g):
            out[row['tag_id']]=g
    return out


def proximity(a):
    out={}
    for k,r in a.items():
        if not all(x in r for x in 'cde'):continue
        y=np.array([r[x]['display_fraction'] for x in 'cde'])
        e=np.array([r[x]['allowed'] for x in 'cde'])
        low=max(y-e)
        high=min(y+e)
        out[k]=dict(c_minus_e=y[0]-y[2],gap_after_stress=low-high,common_row=bool(low<=high))
    return out
def camera_color(frames):
    # post hoc check. R minus B can lose turquoise on a purple screen.
    images=[]
    for n in ('cosmic',LATE):
        cfg=PLAN['inputs'][n]
        f=frames/cfg.get('file',n)
        assert sha(f)==cfg['sha256']
        images.append(np.asarray(Image.open(f).convert('RGB'),np.float32))
    early,late=images
    all_pairs={}
    for how in ['r-b','grey','green']:
        scores=[[compare(early,pa,late,pb,how) for pb in MEN_LATE[1:]] for pa in MEN_EARLY[1:]]
        coeff=np.array([[x['lower_texture'] for x in row] for row in scores])
        permutations=[]
        for p in [(0,1,2),(0,2,1),(1,0,2),(1,2,0),(2,0,1),(2,1,0)]:
            permutations.append(dict(order=''.join('cde'[j] for j in p),mean=np.mean(coeff[range(3),p])))
        all_pairs[how]=dict(scores=scores,mean_by_order=permutations,lower_texture=coeff)
    return dict(scope='Post hoc. All nine channel pairs are evaluated with their own upper fit. This does not replace the red minus blue test.',fields=all_pairs)



def through(a,registrations):
    # the upper-fit test goes from clean to previous.
    # Invert the former RGB-to-channel mapping only after entering the matched print.
    p=registrations['pairs']
    past=MEASUREMENT['sites']['Khafre']
    out={}
    for key,r in a.items():
        rows={}
        for n,u in r.items():
            z=p[n]['clean_to_previous']
            g=p[n]['tagged_to_earlier_clean']
            y=xy(z,[[0.,u['clean_y']]])[0][1]
            yalt=xy(g,[u['tagged_xy']])[0][1]
            idx=None
            test=bool(g['passes'] and z['passes'])
            if n=='b':
                yrgb=y
                src='direct'
            else:
                ix='cde'.index(n)
                src='HVO'[ix]
                t=K['ticks']['hvo'][ix]
                idx=np.polyval(np.polyfit(t,500*np.arange(1,1+len(t)),1),y)
                tr=past['links']['rgb_'+src]
                test=bool(test and tr['passes'])
                slope,off=direction(tr['affine'])
                yrgb=screen((convert(y,K['channel'][ix])-off)/slope,K['composite'])
            w=convert(yrgb,K['composite'])
            prev=past['depth']['routes'][src]
            vec=prev['from_rgb_normalized_to_color']
            zt=screen(vec[0]*w+vec[1],K['rendered'])
            t0,t6=K['ticks']['rendered']
            color=600*(zt-t0)/(t6-t0)
            rows[n]=dict(clean_y_to_prior=y,same_plate_two_fits_delta=yalt-u['clean_y'],
                         eligible=bool(test and prev['eligible']),color_m=color,calibrated_printed_index=idx,
                         earlier_rgb_fraction=w,earlier_rgb_metres=variants(yrgb,np.array(K['ticks']['rgb'])))
        out[key]=rows
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--frames',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    a=ruler()
    rows=TAGS['tags']+TAGS['upper']['upper_tags']
    count=sum(len(r.get(k,[])) for r in rows for k in ['panel_observations','model_observations','picked_sources'])
    out=dict(plan=sha(RULE),picks=sha(MARKS),rows=len(rows),points=count,labels=[q['tag_id'] for q in rows],
             printed_b_ticks_y=TICKS,display=a,common=proximity(a),
             caution='Image fractions increase downwards. Printed meter estimates are positive for depth. Uncertainty adds the pick margin and two percent of the full plot height to each arrow separately. This checks a common image row, not whether an extended shaft can have different labels or features at different heights.')
    if args.frames:
        out['registration']=register(args.frames)
        out['transport']=through(a,out['registration'])
        out['camera_color']=camera_color(args.frames)
    print('Tags with coordinates',len(rows),count,'Printed in section',list(a))
    print('Admit common row',[k for k,r in out['common'].items() if r['common_row']])
    args.out.write_text(json.dumps(out,indent=1,allow_nan=False,default=unpack)+'\n')


if __name__=='__main__':main()

