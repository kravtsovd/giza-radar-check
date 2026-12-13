"""Opposite looks at Hawara. Source and query stored with each result."""
# do not count terrain tiles or duplicate metadata as repeat visits.
import requests,json
from collections import Counter
from pathlib import Path
from shapely.geometry import shape,Point
where='POLYGON((30.87 29.24,30.93 29.24,30.93 29.30,30.87 29.30,30.87 29.24))'
par=dict(platform='Sentinel-1',start='2014-01-01T00:00:00Z',end='2026-12-13T11:59:00Z',intersectsWith=where,output='geojson',maxResults=4000,flightDirection='DESCENDING')
url='https://api.daac.asf.alaska.edu/services/search/param'
r=requests.get(url,params=par,timeout=85)
r.raise_for_status()
j=r.json()['features']
z=[{k:v for k,v in q['properties'].items() if k in ('sceneName','processingLevel','beamModeType','pathNumber','flightDirection','startTime','polarization')}|{'geo':q['geometry']} for q in j]
Path("opposite.json").write_text(json.dumps(dict(source=url,query=par,records=z),separators=(',',':'))+'\n')
print(len(z),Counter((q['pathNumber'],q['processingLevel']) for q in z))
a=[q for q in z if q['processingLevel']=='GRD_HD' and q['geo'] and shape(q['geo']).contains(Point(30.8989,29.2741))]
print(len(a),Counter(((q['startTime'] or '-')[:4],q['polarization']) for q in a))
print([q['sceneName'] for q in a[:3]+a[-2:]])
