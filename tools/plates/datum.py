"""Check two readings of a reference height used in a public demonstration.
https://github.com/kravtsovd/giza-radar-check/issues/40
The scale test needs only Python. With --inputs, supply the two PDFs named
trevi.pdf, aeg.pdf, and 002807.jpg (Spoleto at 2807 seconds, 1920 x 1080).
Recomputes the visual check using PyMuPDF, opencv-python and numpy.
"""
from pathlib import Path
from argparse import ArgumentParser
from itertools import product
from hashlib import sha256
import json, statistics
PAPERS={
    'trevi': ('https://trevispa.com/it/wp-content/uploads/sites/2/2025/06/FoundationDrillin_Oct2018.pdf',5,
              'bfb1f04aee12d1d657b056e313db0f5290b418dd7848ac689de03e35308aeb5b'),
    'aeg': ('https://aeg.memberclicks.net/assets/TechnicalWG/2-04-Paul-Emergency_Repairs_to_Mosul_Dam_Iraq-%20A_High_Risk_Dam_on_Karst_Foundation_Dec2021_AEG-USSD_Workshop.pdf',14,
            '142338dd43119a09fdb47f8731349068b80cde30bbb30bf61a6524b64024f741')
}
TALK='https://www.youtube.com/watch?v=JUdocRQ7NyQ&t=2807s'
TICKS=[(214.5,350),(303.5,300),(392.5,250),(481.5,200)]
CREST,MARK=343.,405.5
def scale():
    # The earlier schematic and the scaled section have different crest labels.
    def offset(rows,y):
        mid=statistics.mean(rows)
        slope=sum((row-mid)*(h-275) for row,(_,h) in zip(rows,TICKS))/sum((row-mid)**2 for row in rows)
        level=275+slope*(y-mid)
        return CREST-level
    rows=[row for row,h in TICKS]
    d=offset(rows,MARK)
    bound=[offset([r+dr for r,dr in zip(rows,delta)],MARK+dy)
           for delta in product((-1.,1.),repeat=4) for dy in (-4.,4.)]
    return dict(sources=PAPERS,speech=TALK,section='AEG PDF p.14, width 1200 px, image origin top left',
                ticks_row_elevation_m=TICKS,typical_section_crest_m=CREST,schematic_crest_m=341,
                published_overall_height_m=113,overall_sources=['Trevi p.3','AEG p.13'],
                gallery_symbol_row=MARK,crest_to_symbol_m=round(d,3),
                refits_margin_px=dict(symbol=4,each_tick=1),
                refits_extremes_m=[round(min(bound),3),round(max(bound),3)],
                qualification='Drawing check at one section only. Corner refits are a sensitivity check, not a confidence interval. The talk gives no location or vertical calibration for its reconstructed slice.',
                paper='https://doi.org/10.1109/JSTARS.2020.3030977',
                paper_check='Table V compares rates. Figure 27 uses pixel distance and energy. The later slide may represent a different calculation.')
def images(folder):
    import cv2 as cv, numpy as np, pymupdf as pdf
    cv.setNumThreads(1)
    cv.setRNGSeed(341)
    def page(key):
        url,p,sha=PAPERS[key]
        source=folder/(key+'.pdf')
        assert sha256(source.read_bytes()).hexdigest()==sha
        with pdf.open(str(source)) as doc:
            a=doc[p-1]
            z=1200/a.rect.width
            img=a.get_pixmap(matrix=pdf.Matrix(z,z),alpha=False,colorspace=pdf.csRGB)
            return cv.cvtColor(np.frombuffer(img.samples,np.uint8).reshape(img.height,img.width,3),cv.COLOR_RGB2GRAY)
    frame=folder/'002807.jpg'
    f=cv.imread(str(frame),cv.IMREAD_GRAYSCALE)
    assert f.shape==(1080,1920)
    assert page('aeg').shape==(900,1200)
    t=page('trevi')[:398,:730]
    u=f[225:619,265:984]
    # Exclude the crest label and the entire arrow while estimating the alignment.
    mask=np.full_like(t,255)
    mask[30:108,394:566]=0
    mask[338:,640:]=0
    sift=cv.SIFT_create(contrastThreshold=.016)
    t0=t.copy()
    t0[30:108,394:566]=int(np.median(t0[:110,391:571]))
    ka,da=sift.detectAndCompute(t0,mask)
    kb,db=sift.detectAndCompute(u,None)
    pairs=[a for a,b in cv.BFMatcher().knnMatch(da,db,k=2) if a.distance<.74*b.distance]
    x=np.array([ka[p.queryIdx].pt for p in pairs])
    y=np.array([kb[p.trainIdx].pt for p in pairs])
    a,valid=cv.estimateAffine2D(x,y,ransacReprojThreshold=2.5)
    selected=valid.ravel()==1
    assert selected.sum()>=12
    err=np.linalg.norm(x@a[:,:2].T+a[:,2]-y,axis=1)[selected]
    def corr(dx=0,dy=0):
        b=a.copy()
        b[:,2]+=(dx,dy)
        moved=cv.warpAffine(u,b,t.shape[::-1],flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
        roi=np.s_[36:70,451:560]
        return float(np.corrcoef(t[roi].flatten(),moved[roi].flatten())[0,1])
    neighbors=[corr(i,j)for i,j in [(0,24),(0,-24),(40,0),(-40,0)]]
    return dict(reference='Trevi PDF p.5, width 1200, upper 730 by 398 px',
                frame_sha256=sha256(frame.read_bytes()).hexdigest(),time_s=2807,frame_origin=[265,225],
                match_count=len(pairs),inlier_count=int(selected.sum()),median_error_px=round(float(np.median(err)),3),
                affine=a.round(6).tolist(),patch=[451,36,560,70],patch_corr=round(corr(),4),
                displaced_label_corr=[round(v,4) for v in neighbors],opencv=cv.__version__,pdf=pdf.VersionBind,
                limitation='Post hoc illustration match. Pixel correlations under four offsets are descriptive. No SAR measurement is inferred.')
if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--inputs',type=Path)
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    data=scale()
    if args.inputs:
        data['comparison']=images(args.inputs)
    s=json.dumps(data,indent=2,allow_nan=False)
    if args.out:
        args.out.write_text(s+'\n')
    print(s)
