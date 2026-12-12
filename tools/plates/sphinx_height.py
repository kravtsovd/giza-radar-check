"""Compare height ratios in three published tables. No image interpretation enters this arithmetic."""
# a scale change cancels only for dimensions along the same axis using matching landmarks.
from pathlib import Path
import hashlib, json
from itertools import combinations

GALLERY='https://archaeologicalrescue.org/wp-content/uploads/2026/06/'
SOURCE=[
 (61,'56d4132c90dd61e2d2576c216cdf70f8aebeb8e9e81a7100d371702555e1bc9b','lower left, four-view summary, second line',[18,1832,1034,2085]),
 (62,'8ef1c54653227ff89fa4f39d2fa5baa7d4a3c3f453e6657a0ac189bdcea82168','bottom center, total height and head height, column marked metres',[1399,1470,2006,2039]),
 (63,'2bf3692dc2a120c85b1cb28fcf1ce8579472c4e1c8167b7a12403381a5789bb9','section 6, third ratio',[2700,1375,3300,1786])]
def calculate():
    readings=[(1,3.25,0,0.005),(1.32,3.25,0.005,0.005),(0.38,1,0.005,0)]
    records=[]
    for (page,h,place,box),(x,y,dx,dy) in zip(SOURCE,readings):
        records.append(dict(page=page,url=GALLERY+str(page-21)+'.jpg',sha256=h,location=place,box_xyxy=box,
                       numerator=x,denominator=y,half_widths=[dx,dy],fraction=x/y,interval=[(x-dx)/(y+dy),(x+dx)/(y-dy)]))
    gaps=[]
    for a,b in combinations(records,2):
        lo=max(a['interval'][0],b['interval'][0])
        hi=min(a['interval'][1],b['interval'][1])
        gaps.append(dict(pages=[a['page'],b['page']],minimum_gap=lo-hi))
    return dict(program=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                gallery='https://archaeologicalrescue.org/giza/secondsphinx/',
                question='Can vertical rescaling alone reconcile head height divided by total height?',
                resolution='The 1 on p61 denotes a normalized ratio. Every measured value is rounded to the nearest displayed unit. On p63 a ratio is printed directly. All images are 3308 by 2479 pixels.',
                records=records,comparisons=gaps,disjoint=all(g['minimum_gap']>0 for g in gaps),
                p62_head_height_divided_by_total_length=1.32/4.15,
                limits='A change of endpoint, estimation method or input geometry can change the answer. The three pages are not promised to use identical endpoints. No inference about the existence of a statue.')
if __name__=='__main__':
    print(json.dumps(calculate(),indent=2,allow_nan=False))

