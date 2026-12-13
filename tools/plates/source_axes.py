"""Check the page numbers and units against local copies of five public PDFs.

No network or project credentials. Pin bytes before checking the text. A search result
can index the preprint under a publisher link. See https://doi.org/10.3390/rs18162679.
"""
import argparse
from pathlib import Path
import json
import hashlib
import re
import subprocess

D=Path(__file__).parent
OUT=D/'source_axes.json'
FILES={
  "preprint": [
    "https://arxiv.org/pdf/2208.00811v1",
    "906b9c64e2537a24d8e473a9dbce00c2a866a8e4dd98d6e6042cd0575c53d35c",
    37,
    {
      "5": [
        "chirpbandwidth250mhz",
        "stripmap",
        "prt0.23ms"
      ],
      "11": [
        "12500",
        "42000",
        "3.71m"
      ],
      "29": [
        "tapemeasuringwall"
      ]
    }
  ],
  "journal": [
    "https://mdpi-res.com/d_attachment/remotesensing/remotesensing-14-05231/article_deploy/remotesensing-14-05231.pdf?version=1666593872",
    "29d7be57ed9522e916ca347724f1f427e74a63a8eb349d8016dd384e7977c79d",
    46,
    {
      "6": [
        "chirpbandwidth400mhz",
        "22khz",
        "spotlight",
        "0.23ms"
      ],
      "16": [
        "12,500",
        "25,000",
        "42,000",
        "84,000",
        "0.92m"
      ],
      "21": [
        "1mofspatialresolution"
      ],
      "38": [
        "tapemeasuringwall"
      ]
    }
  ],
  "revised": [
    "https://mdpi-res.com/d_attachment/remotesensing/remotesensing-14-05231/article_deploy/remotesensing-14-05231-v2.pdf",
    "e987c54facf2f04826b9dfe6b24813a990416399d025c07f29b567a4f98e21c0",
    44,
    {
      "6": [
        "chirpbandwidth400mhz",
        "22khz",
        "spotlight",
        "0.23ms"
      ],
      "15": [
        "12,500",
        "25,000",
        "42,000",
        "84,000",
        "0.92m"
      ],
      "21": [
        "1mofspatialresolution"
      ],
      "36": [
        "tapemeasuringwall"
      ]
    }
  ],
  "building": [
    "https://strathprints.strath.ac.uk/82820/1/Fiscante_etal_IGARSS_2022_Towards_3D_synthetic_aperture_radar_echography.pdf",
    "ccd79fc8bfc7e97735597c9d21e8baada7daa92b399c232fd076c08eb0ead740",
    4,
    {
      "2": [
        "0.8minrangeandazimuth",
        "24khz",
        "1000dopplersubapertures",
        "half"
      ]
    }
  ],
  "handbook": [
    "https://www.asi.it/wp-content/uploads/2021/02/CSG-Mission-and-Products-Description_issue-A-1.pdf",
    "f1cd28ec8f68112e9eb72cb599bd2edb322d715e35fa3e35d6d1336842606ca2",
    217,
    {
      "20": [
        "spotlight-2c",
        "0.8x0.8m"
      ],
      "64": [
        "[001-049]forspotlight2a",
        "[001-049]forspotlight2b",
        "[001-049]forspotlight2c"
      ]
    }
  ]
}


def inspect(sources):
    # distinguish the preprint, journal typesetting, and later revision before comparing words.
    rows={}
    for name,(url,sha,pages,tests) in FILES.items():
        path=getattr(sources,name).resolve()
        with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha
        text=subprocess.check_output(['pdftotext','-layout',str(path),'-']).decode()
        parts=text.strip().split('\f')
        assert len(parts)==pages,(name,len(parts))
        for n,marks in tests.items():
            line=re.sub(r'\s+','',parts[int(n)-1]).lower()
            for token in marks:
                assert token.lower() in line,(name,n,token)
        rows[name]=dict(source=url,sha256=sha,pages=pages,checked_pages=list(map(int,tests)))
    return rows


def calculate(sources):
    observations=inspect(sources)
    fig=json.loads((D/'pdf_results.json').read_text())
    assert fig['journal']['sha256']==FILES['journal'][1]
    differences=dict(azimuth_and_range=dict(source='building',listed_m=.8,calculated_half_aperture_azimuth_m=.8*2,
              band_kHz=24,description='The building paper reports a synthesized band. It gives about 1000 overlapping views and half the azimuth band.'),
              handbook=dict(mode='Spotlight-2C',nominal_resolution_m=[.8,.8],also_using_001_to_049=['2A','2B'],
              implication='A beam number in this interval does not establish 2C by itself. The building experiment does not identify a pass over Khufu.'),
              preprint=dict(mode_table='Stripmap',chirp_MHz=250,duration_s=5,depth_example=6000/12500*650000/84000),
              both_journal_pdfs=dict(mode_table='Spotlight',chirp_MHz=400,duration_s=15,bandwidth_kHz=22,
              depth_example=6000/25000*650000/168000,claimed_spatial_m_per_pixel=1.,manual_scale='Pyramid base for the measured drawing'),
              timing=dict(rate_Hz=2000,interval_ms=.23,interval_implied_ms=.5,rate_implied_Hz=1000/.23))
    return dict(files=observations,readings=differences,status='https://www.mdpi.com/2072-4292/18/16/2679',
       conclusion='The half-aperture explanation has a published precedent along azimuth. A vertical point response or a documented grid export would test the depth axis.',
       limits=['Timing values disagree for a single periodic stream. A synthesized bandwidth is a separate quantity.',
               'Nominal resolution and digital grid spacing are distinct. A later resampling step could set a different spacing.',
               'Both complete journal PDFs inspected here give the revised numerical example. Stripmap and the 3.71 m example were verified in the preprint.'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in FILES:p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    data=calculate(a)
    if a.check:assert json.loads(OUT.read_text())==data
    else:
        with OUT.open('x') as f:f.write(json.dumps(data,indent=1,allow_nan=False)+'\n')
    print('Verified',len(data['files']),'PDFs,',sum(len(v['checked_pages']) for v in data['files'].values()),'page checks.')

