"""Approximate vertical modal components from the published figure, without SAR.
https://strathprints.strath.ac.uk/95029/7/Lotti-etal-SCHM-2026-Monitoring-bridge-vibrations-via-spaceborne-SAR-micro_Doppler.pdf#page=12
"""
from __future__ import annotations

# Marker centres in the 220 dpi crops of Wiley PDF p. 12.
# Each edge's two deck endpoints define its zero-elevation line.
PANEL = {
    2: (
        ((751, 166), (1241, 23), [(833, 163), (914, 140), (996, 94), (1078, 47), (1159, 25)]),
        ((784, 195), (1275, 52), [(866, 193), (948, 170), (1030, 124), (1111, 78), (1193, 55)]),
    ),
    3: (
        ((10, 542), (501, 400), [(92, 495), (174, 475), (256, 472), (337, 470), (419, 444)]),
        ((44, 571), (533, 428), [(126, 567), (208, 546), (289, 501), (371, 456), (452, 429)]),
    ),
    4: (
        ((751, 542), (1242, 400), [(833, 529), (914, 487), (996, 447), (1078, 440), (1159, 435)]),
        ((784, 570), (1274, 429), [(866, 559), (948, 518), (1030, 477), (1111, 470), (1193, 464)]),
    ),
    5: (
        ((10, 902), (501, 762), [(92, 891), (174, 850), (256, 809), (337, 802), (419, 796)]),
        ((44, 932), (533, 790), [(126, 897), (208, 890), (289, 884), (371, 845), (452, 802)]),
    ),
    6: (
        ((751, 903), (1242, 762), [(833, 896), (914, 833), (996, 830), (1078, 825), (1159, 762)]),
        ((784, 932), (1274, 790), [(866, 925), (948, 862), (1030, 860), (1111, 853), (1193, 791)]),
    ),
    7: (
        ((10, 167), (501, 27), [(92, 124), (174, 100), (256, 90), (337, 50), (418, 32)]),
        ((44, 198), (533, 56), [(126, 154), (207, 130), (289, 120), (371, 81), (452, 60)]),
    ),
    8: (
        ((751, 168), (1242, 27), [(833, 123), (914, 137), (996, 99), (1078, 51), (1159, 66)]),
        ((784, 197), (1274, 55), [(866, 190), (948, 127), (1030, 126), (1111, 118), (1193, 57)]),
    ),
    9: (
        ((10, 190), (501, 50), [(92, 150), (174, 155), (255, 96), (336, 108), (418, 57)]),
        ((43, 220), (533, 78), [(125, 184), (207, 190), (288, 127), (370, 142), (452, 89)]),
    ),
}


def heights(west_end, east_end, nodes):
    x0, y0 = west_end
    x1, y1 = east_end
    slope = (y1 - y0) / (x1 - x0)
    return [y0 + (x - x0) * slope - y for x, y in nodes]


import numpy as np

HZ=np.asarray([.380,.545,.753,.852,1.056,1.481,1.566,1.825,2.215])


def shapes(stations,x):
    # the first mode is lateral. Its half sine is a proxy, not a digitized vertical response.
    out=[np.tile(np.sin(np.pi*x[:,None]/128),(1,2))]
    points=[0.,*stations,128.]
    for i in range(2,10):
        vals=np.array([heights(*edge) for edge in PANEL[i]])
        q=np.round(vals/np.max(abs(vals)),2)
        out.append(np.column_stack([np.interp(x,points,np.r_[0.,y,0.]) for y in q]))
    return np.array(out)

