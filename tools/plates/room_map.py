"""Compare the two Figure 6 annotations and the six second-level rooms. No scene data required."""
import json
import math
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent


def ellipse(bounds):
    x,y=bounds[0]
    a,b=bounds[1]
    return (a+x)/2,(b+y)/2,(a-x)/2,(b-y)/2


def agreement(first,second,bins):
    # integrate vertical slices of the ovals after image registration, never the rectangular bounding boxes.
    l=max(x-w for x,y,w,h in [first,second])
    r=min(x+w for x,y,w,h in [first,second])
    def band(o,t):
        x,y,w,h=o
        s=h*math.sqrt(max(0.,1-((t-x)/w)**2))
        return y-s,y+s
    step=(r-l)/bins
    intersection=0.
    for i in range(bins):
        t=l+step*(i+.5)
        a,b=band(first,t)
        c,d=band(second,t)
        intersection+=max(min(b,d)-max(a,c),0)*step
    area=[w*h*math.pi for x,y,w,h in [first,second]]
    return dict(center_distance_px=math.dist(first[:2],second[:2]),
                share_of_each=[intersection/x for x in area],
                intersection_over_union=intersection/(sum(area)-intersection))


def main():
    r=json.loads((HERE/'inventory_results.json').read_text())
    a=ellipse(r['jan']['oval_px'])
    b=ellipse(r['march_mark_in_january_px'])
    z=agreement(a,b,8000)
    assert abs(z['intersection_over_union']-agreement(a,b,16000)['intersection_over_union'])<1e-6
    # use named axes as spoken. The doorway at E and alcove at G are not interchangeable with room dimensions.
    survey={'C':[2.40,3.20,1.58], 'D':[1.85,2.90,2.20], 'E':[1.50,2.35,2.40],
            'F':[2.10,2.55,2.45], 'G':[2.40,2.00,2.43], 'H':[1.60,2.40,2.50]}
    talk=[2.30,3.00,2.10]
    results={}
    for k,v in survey.items():
        err=[round(i-j,4) for i,j in zip(talk,v)]
        results[k]=dict(printed=v,spoken_minus_printed=err,largest_m=max(map(abs,err)),
                        largest_plan_only_m=max(map(abs,err[:2])),rms_m=math.sqrt(sum(i*i for i in err)/3))
    letters=list(survey)
    orders=[''.join(letters[(i+d*j)%6] for j in range(6)) for i in range(6) for d in (-1,1)]
    two_large=[order for order in orders if set(order[j] for j in (1,4))==set('DG')]
    assert len(two_large)==4 and len(set(orders))==12
    return dict(scope='Document comparison. All letters are hypotheses. No depth, mineral or void is inferred from the video.',
        sources=dict(archive='https://d1g9lvwdq3dcse.cloudfront.net/images/MFA-images/Giza/GizaImage/full/library/hawass_fs_oconnor.pdf',
            archive_sha256='6432a210d78050a9effec1b6032d059e4ba0fbc1fb31c1db524d1bbab33a3bf6',
            pages='Hawass 2007 pp. 381 and 383-387, Fig. 4. E dimensions describe the entrance. G excludes its niche.',
            talk='https://www.youtube.com/watch?v=Av5KUNNq8qQ&t=1290s',
            wall='https://www.youtube.com/watch?v=Av5KUNNq8qQ&t=1484s',
            january='https://doi.org/10.5281/zenodo.18184072',march='https://doi.org/10.5281/zenodo.19112049',
            first_wall_paper='https://doi.org/10.5281/zenodo.18327956'),
        order='Width, depth into the room, height in metres. The guest says these are approximations. Errors compare numbers, not known survey precision.',
        talk=talk,differences=results,orders=orders,consistent_with_two_large=two_large,
        condition='Follow the perimeter in either direction, starting anywhere. Only if the two objects in rooms 2 and 5 are D and G. No direction or object match is assumed certain.',
        walls='The speaker corrects east to south in room 1. He separately mentions the rear wall. Hawass describes modern plaster on shaft cracks. The location of that plaster relative to these walls is unspecified.',
        images=dict(input='inventory_results.json',january=list(a),march_in_january=list(b),axes='centre x, centre y, radii x and y in pixels',
            aligned_pearson_held_half=r['right']['pearson_rgb'],oval_comparison=z,
            caution='An annotation refers to claimed burials in January and to a possible rear wall anomaly in March. Partial overlap cannot establish their positions. Correlated texture precludes counting these figures as independent support.'))


if __name__=='__main__':
    report=main()
    if sys.argv[1:]==['--check']:
        assert report==json.loads((HERE/'room_map.json').read_text())
        print('Room and annotation comparison verified.')
    elif len(sys.argv)==1:
        print(json.dumps(report,indent=2,allow_nan=False))
    else:
        raise SystemExit('Use --check or no arguments.')

