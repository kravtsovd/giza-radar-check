"""Check how often a visual control recurs and what its annotation actually says.
https://github.com/kravtsovd/giza-radar-check/issues/40
--detail needs a folder of decoded frames, with a directory per video.
--readings optionally needs the caption cache in id.json files (cues: [start,end,words]).
The public list reports the candidate seconds and links, without transcribing the speech.
"""
from pathlib import Path
from argparse import ArgumentParser
from hashlib import sha256
import json,re
PANELS=[
 ('JUdocRQ7NyQ',2983,[[240,177],[1678,177],[1678,933],[240,933]]),
 ('bhaz6vd4nSI',7408,[[1183,684],[1789,684],[1789,1002],[1183,1002]]),
 ('bM8vzUUZdVM',6624,[[209,415],[1195,415],[1195,938],[209,938]]),
 ('6PrqAi9Yf7M',4658,[[293,94],[1774,91],[1852,783],[228,783]]),
 ('JUdocRQ7NyQ',2941,[[978,90],[1619,90],[1619,426],[978,426]]),
 ('bhaz6vd4nSI',7393,[[1493,646],[1764,646],[1764,789],[1493,789]]),
]
def link(vid,t):
    return 'https://www.youtube.com/watch?v='+vid+'&t='+str(t)+'s'
def compare(folder):
    import cv2 as cv, numpy as np
    cv.setRNGSeed(40)
    cv.setNumThreads(1)
    # Remove captions and the slide edge before comparing the center texture.
    h,w=204,438
    corners=np.float32([[0,0],[w,0],[w,h],[0,h]])
    y,x=np.indices((h,w))
    keep=(y>10)&(y<h*.78)&(x>18)&(x<w-18)
    first=keep&((4*x//w+4*y//h)%2==0)
    second=keep&~first
    def score(a,b,k=second):
        return round(float(np.corrcoef(a[k],b[k])[0,1]),5)
    def read(d):
        v,s,p=d
        f=folder/v/(str(s).zfill(6)+'.jpg')
        img=cv.imread(str(f))
        a=cv.warpPerspective(img,cv.getPerspectiveTransform(np.float32(p),corners),(w,h))
        b,g,r=cv.split(a.astype('f'))
        z=.50*r+.37*g-.13*b
        texture=cv.GaussianBlur(z,(0,0),1)-cv.GaussianBlur(z,(0,0),5)
        return texture,sha256(f.read_bytes()).hexdigest()
    panels=[read(item)for item in PANELS]
    ref=panels[0][0]
    det=cv.SIFT_create(contrastThreshold=.011)
    def features(z):
        return det.detectAndCompute(np.clip(128+z*1.9,0,255).astype('uint8'),first.astype('uint8')*255)
    kr,dr=features(ref)
    checks=[]
    for n,(m,sha)in enumerate(panels):
        vid,s,c=PANELS[n]
        k,d=features(m)
        pairs=[a for a,b in cv.BFMatcher().knnMatch(d,dr,k=2) if a.distance<.78*b.distance]
        a=np.eye(3)
        count=0
        if len(pairs)>=8:
            u=np.float32([k[p.queryIdx].pt for p in pairs])
            v=np.float32([kr[p.trainIdx].pt for p in pairs])
            h1,valid=cv.findHomography(u,v,cv.RANSAC,3.)
            if h1 is not None:
                count=int(valid.sum())
                if count>=8 and np.max(np.linalg.norm(cv.perspectiveTransform(corners[None],h1)[0]-corners,axis=1))<36:
                    a=h1
        moved=cv.warpPerspective(m,a,(w,h))
        checks.append(dict(video=vid,time=s,link=link(vid,s),corners=c,sha256=sha,inliers=count,
                           corner_refinement=a.round(6).tolist(),uncorrected_score=score(ref,m),
                           holdout=score(ref,moved),mirrored=score(ref,moved[:,::-1]),fit=score(ref,moved,first)))
    return checks
def candidate_list(folder):
    # Captions in several languages misspell the plant name. This is a discovery filter.
    q=re.compile(r"\b(?:m[oau][usz]*s?[sz][ou]?[oaue]{0,2}l|мосул\w*|الموصل|موصل|mossul|mawsil)\b",flags=re.I)
    p=re.compile(r"\b(?:kapl\w*|capl[aá]n\w*|Каплан\w*|فرانسيس|كابلان|francis|frensis|turb[ií]n\w*|турбин\w*|توربين\w*)\b",flags=re.I)
    d=re.compile(r"\b(?:dam[s]?|damme|damm|diga|dighe|presa|barrage|staudamm|плотин\w*|سد|represa|barragem)\b",flags=re.I)
    rows=[]
    files=sorted(folder.glob('*.json'))
    for f in files:
        cues=json.loads(f.read_text())['cues']
        def times(pat):
            return sorted({int(s)for s,e,y in cues if pat.search(y)})
        marks=times(q)
        pieces=times(p)
        wall=times(d)
        targeted=[k for k in pieces if any(abs(k-j)<=430 for j in wall+marks)]
        if not (marks or targeted):
            continue
        rows.append(dict(id=f.stem,first=link(f.stem,(targeted or marks)[0]),
                         name_candidates=marks,paired_candidates=targeted))
    return dict(caption_files=len(files),any_candidate=len(rows),paired=sum(bool(x['paired_candidates'])for x in rows),
                filters=dict(name=q.pattern,subject=p.pattern,context=d.pattern,window_seconds=430),rows=rows)
if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--detail',type=Path,required=True)
    parser.add_argument('--readings',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    data=dict(panels=compare(args.detail),purpose='Frames 1-4 show the group, 5-6 a different individual panel. The same image may appear in many videos. Descriptive only, no physical distance or significance follows.',
              interpretation='An inventory can agree for a group of plants and disagree for one plant.',
              inventory='https://e-university.tu-sofia.bg/e-conf/files/227/ELMA2008_Proceedings_Vol1.pdf#page=182',
              grouping='https://openjicareport.jica.go.jp/pdf/12229571.pdf#page=221')
    if args.readings:data['search']=candidate_list(args.readings)
    js=json.dumps(data,indent=2,allow_nan=False)
    if args.out:args.out.write_text(js+'\n')
    for p in data['panels']:print(p['video'],p['time'],p['inliers'],p['uncorrected_score'],p['holdout'],p['mirrored'])
    if args.readings:print(data['search']['caption_files'],data['search']['any_candidate'],data['search']['paired'])
