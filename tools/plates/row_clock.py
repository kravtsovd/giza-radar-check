"""A conditional pixel-to-delay test against two previously registered Khafre displays.
See https://github.com/kravtsovd/giza-radar-check/issues/40 and display.py.
No sample frequency, speed, aperture time or acoustic delay is measured here.
"""
import json,hashlib,math
from pathlib import Path
HERE=Path(__file__).resolve().parent
CUES=[
    ("kIZw3wasi8M",1857,"12 to 15 s, divide by four. About three seconds and over five kilometres. No named product."),
    ("KgB7j9YVF74",1436,"10 to 15 s. Listen for about 5 to 7. Limit about 4 to 5 km."),
    ("9V5y8-mlGos",4675,"Mean speed about 2 km/s. Correction to 10 s. More than five kilometres. No specified divisor."),
    ("w0iwJKcc188",573,"A vertical pixel gives a delay. About 10 s observation. No calibrated tick."),
    ("w0iwJKcc188",625,"Spoken multiplication by density at about 675 s. Use a velocity for the viable dimensional version."),
    ("sJQxMYPUAyU",1356,"The English original requires local geology for exact depth. Delay conversion described as approximate."),
    ("UrC0mrWFVo4",8447,"An explanation of time as depth divided by speed with a granite example at 4000 m/s. The Fourier pair appears at 8478 s."),
    ("6BBWf19RMAk",4182,"Menkaure. 1.2 km and a 15 s collection. Delay plus geological composition."),
    ("5aH8tGLQtGk",1482,"Malanga counts pixels to infer 1200 m. The 137 m pyramid lies above the frame. South is on the left."),
    ("oBfenaiMRA8",2888,"The 200 m Osiris figure is suggested in conversation, then linked to the bottom of a scan."),
    ("ZTB7_SFHsGg",2283,"Horizontal, vertical and oblique channels. At 2325 s the height ticks are in pixels."),
    ("6PrqAi9Yf7M",3355,"The Capella plan view is a composite of three Doppler bands. The section is a separate display.")
]
def proof(name):
    path=HERE/name
    return hashlib.sha256(path.read_bytes()).hexdigest()


def feasible(speed,duration,fraction,legs,slope):
    # under uniform sampling a range z spans (z / slope) row intervals. The plotted crop can be a subset of that sequence.
    delay=duration*fraction
    scale=speed*delay/legs
    return dict(speed_m_s=speed,collection_s=duration,used_fraction=fraction,legs=legs,usable_delay_s=delay,
                full_depth_m=scale,intervals_to_cover_full_window=scale/slope,
                delay_per_row_us=1e6*legs*slope/speed,reciprocal_delay_step_Hz=speed/(legs*slope),
                time_648_s=648*legs/speed,time_1200_s=1200*legs/speed)


def run():
    a=json.loads((HERE/"display_pair_plan.json").read_bytes())
    p=json.loads((HERE/"display_results.json").read_bytes())["sites"]["Khafre"]["depth"]
    assert p["valid"][:3]==["H","V","O"]
    sources=[dict(source="https://www.youtube.com/watch?v="+v+"&t="+str(t)+"s",scope=s)for v,t,s in CUES]
    sources.extend(a["sources"][k] for k in ["khRGB","khColor"])
    out=dict(sources=sources,assumed_velocity_comparisons=["https://doi.org/10.5194/gi-8-29-2019","https://arxiv.org/pdf/2208.00811#page=13"],
        inputs={n:proof(n)for n in ("display_pair_plan.json","display_results.json")},
        model="Only for a linear displayed grid. For row j in N intervals, z=v*T*alpha/q*(j-j0)/N. T is collection time. alpha is usable fraction. q=1 or 2. v, j0 and N are unknown for the named targets. One may resample or crop the panel.",
        caution="This compares two labels transported to the same visible coordinates. It does not assign a talk to an acquisition, identify a transmitter, time a wave, test a diffraction algorithm or turn an index step into physical resolution. Reciprocal steps may be padded and are not pulse rates.",
        algebra="Equal normalized sampling and velocity make (alpha=1/4,q=1) and (alpha=1/2,q=2) identical at all indices. Changing both speed and path factor by the same multiple also gives the same plotted distance.",
        channels={})
    out["examples"]=[
        dict(collection_s=t,quarter_one_way_m=v*t/4,half_two_way_m=v*t/2/2,quarter_two_way_m=v*t/4/2,velocity_m_s=v)
        for t in [10,12,15]for v in [2000,4000,6000]]
    for x in out["examples"]:
        assert x["quarter_one_way_m"]==x["half_two_way_m"]
    for j,ch in enumerate("HVO"):
        r=p["routes"][ch]
        assert r["eligible"]
        ax=r["index_axis"]
        box=a["Khafre"]["channel"][j]
        count=(box[3]-box[1])/ax["slope"]
        assert 3000<count<3250
        zero,mid,last=r["from_rgb_0_650_1200"]
        start,stop=r["from_color_0_600"]
        out["channels"][ch]=record=dict(estimated_rows_in_plate=count,axis=ax,comparison={})
        for k,s,v0,x648 in [("RGB_first",650/(mid-zero),zero,r["rgb_648_index_adjacent"]),
                  ("RGB_ends",1200/(last-zero),zero,r["rgb_648_index_endpoints"]),
                  ("single_scale",600/(stop-start),start,r["rendered_648_index"])]:
            assert abs(s*(x648-v0)-648)<1.e-8
            full=s*count
            grid=[feasible(v,t,frac,q,s)for t in (10,12,15)for frac in (.25,.5)for q in (1,2)for v in (2000,4000,6000)]
            assert full<min(m["full_depth_m"]for m in grid)
            record["comparison"][k]=dict(m_per_index=s,zero=v0,index_648=x648,delta_rows=x648-v0,
                     implied_full_panel_m_if_extended_linearly=full,fraction_of_5km=full/5000,
                     duration_2km_s_one_way=full/2000,two_way=full/1000,conditional_grid=grid)
        record["ratio_m_per_index"]=r["rgb_m_per_index"]/r["rendered_m_per_index"]
        record["delta_index_648_endpoints"]=r["rendered_648_index"]-r["rgb_648_index_endpoints"]
    return out


if __name__=="__main__":
    report=run()
    for k,r in report["channels"].items():
        print(k,round(r["estimated_rows_in_plate"],2),round(r["delta_index_648_endpoints"],2))
        for name,v in r["comparison"].items():
            print(name,*(round(v[s],6)for s in ("m_per_index","index_648","implied_full_panel_m_if_extended_linearly","duration_2km_s_one_way")))
    (HERE/"row_clock.json").write_text(json.dumps(report,indent=1,allow_nan=False)+"\n")

