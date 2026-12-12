"""Check the excluded word near the edge. This is a manual, post hoc reading, not a repair of either detection rule."""
from rings import *
from hashlib import sha256
def evaluate(clip,out):
    # the cursor changes appearance against the white margin. Only the word timing and coordinates are measured here.
    assert sha(clip)==src['sha256']
    rfile=HERE/'rings_results.json'
    assert sha(rfile)=='c25bb8797adfc88693c6f4f4dc7bb31be4d003d04f058062dcea5e84966246cd'
    ring=json.loads(rfile.read_bytes())
    cue=plan['cursor']['words'][3]
    assert cue==3393.28
    record=ring['words'][3]
    assert not record['ok'] and abs(record['t']-cue)<1/60
    xy=[849,956]
    m=ring['intervals'][0]['panels']['H']['geometry']
    centres={k:np.array(row['centre'])for k,row in m.items()}
    # Confirm the position of the cross in native pixels on a high-key background, without using the printed depth for the detection.
    rect=[760,840,960,996];u,v=rect[:2]
    batch=list(frames(clip,cue-.55,cue+.55,rect))
    mid=np.median([frame for _,frame in batch],axis=0)
    it=min(batch,key=lambda pair:abs(pair[0]-cue))
    assert abs(it[0]-record['t'])<1e-5
    crop_hash=sha256(it[1].tobytes()).hexdigest()
    l=xy[0]-u;t=xy[1]-v
    changes=abs(it[1]-mid)
    yy,xx=np.indices(it[1].shape)
    area=(changes>=32)&(abs(yy-t)<=20)&(abs(xx-l)<=20)
    index=area.nonzero()
    bounds=[u+index[1].min(),v+index[0].min(),u+index[1].max(),v+index[0].max()]
    assert len(index[0])>=100
    assert bounds[0]<=xy[0]-5 and bounds[1]<=xy[1]-5 and bounds[2]>=xy[0]+5 and bounds[3]>=xy[1]+5
    windows=[]
    for duration in [.10,.25,.5,1.]:
        allrows=[s for s in ring['track']if abs(s['t']-cue)<=duration+1e-5]
        good=[s for s in allrows if s.get('panel')]
        by={}
        for k in HVO:
            others=[r for r in good if r['panel']==k]
            if not others:continue
            by[k]=dict(n=len(others),row_range=np.percentile([r['xy'][1]for r in others],[0,50,100]),
                       displayed_range=np.percentile([r['where']['metres']['piecewise']for r in others],[0,50,100]))
        windows.append(dict(half_seconds=duration,total=len(allrows),on_plot=len(good),panels=by))
    report=dict(program=sha(Path(__file__)),first_pass=sha(prior),second_pass=sha(rfile),
        source='https://www.youtube.com/watch?v=gDcPBPx0Fv8&t=3393s',cue_asr=cue,frame_time=it[0],
        luma_crop=rect,luma_sha256=crop_hash,manual_reading=xy,changed_bounds=bounds,changed_count=len(index[0]),
        H_last_row=shown['channel'][0][-1]-1,row_for_1200=centres['1200'][1],below_last_px=xy[1]-shown['channel'][0][-1]+1,
        distances_px={k:np.linalg.norm(np.array(xy)-p)for k,p in centres.items()},
        nearby_without_manual_point=windows,
        context='The cursor is over tick labels just outside the H raster, close to the row extrapolated for 1200. No reading in metres at the cursor. A short time shift selects the right terminal, the margin or the other side of the loop. The video is compatible with pointing to the bottom region. It does not designate an unambiguous measured floor at a particular peak.')
    out.write_text(json.dumps(report,default=unpack,indent=1,allow_nan=False)+'\n')
    print(sha(out),bounds)
if __name__=='__main__':
    p=ArgumentParser()
    for k in ['clip','out']:p.add_argument('--'+k,type=Path,required=True)
    f=p.parse_args()
    evaluate(f.clip,f.out)

