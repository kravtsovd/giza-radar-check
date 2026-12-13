"""Verify the Figure 15 match on the native Sentinel grid.
Original product IDs and JPEG hashes are in hawara_inputs.json. One sample per ground-range cell.
"""
# resampling many PDF pixels per radar sample gives a misleading apparent sample count.
from hawara_inputs import Path,json,np,load,Image,hashlib,PICS
from scipy.stats import spearmanr
def measure(meta,path,line):
 p=Path('figure14-107.jpeg')
 assert hashlib.sha256(p.read_bytes()).hexdigest()==PICS['14-107']
 # Test a different color channel, sample method, spatial filter and metric. Alignment remains fixed.
 printed=np.asarray(Image.open(p).convert('RGB'))[3:570,214:394,0].astype(float)
 radar=np.load(path,allow_pickle=False)[::-1].astype(float)
 x0,y0,sx,sy=line['origin_scale']
 y,x=np.mgrid[191:420,300:401]
 col=np.rint((x-x0)/sx).astype(int);row=np.rint((y-y0)/sy).astype(int)
 keep=(row>=8)&(row<printed.shape[0]-8)&(col>=8)&(col<printed.shape[1]-8)
 keep&=((row//32+col//32)%2==1)&(row%32>=6)&(col%32>=6)&(row%32<26)&(col%32<26)
 def measure(dy,dx):
  ref=radar[y+dy,x+dx]
  q=printed[np.clip(np.rint((y+dy-y0)/sy).astype(int),0,printed.shape[0]-1),
    np.clip(np.rint((x+dx-x0)/sx).astype(int),0,printed.shape[1]-1)]
  return np.stack([ref,q])
 src=measure(0,0)
 lap=4*src-measure(-1,0)-measure(0,1)-measure(0,-1)-measure(1,0)
 a,b=lap[:,keep]
 return dict(date=line['date'],n=len(a),spearman=float(spearmanr(a,b).statistic),
      same_sign=float(np.sum(a*b>0)/np.sum(a*b!=0)),ties=int(np.sum(a*b==0)))
def run():
 p=Path('hawara_inputs.json');o=json.loads(p.read_bytes())
 d={row['date']:row for row in o['records'] if row['panel']=='15' and row['band']=='vv'}
 checks=[measure(meta,path,d[meta['date'][:10]]) for meta,path in load()]
 checks.sort(key=lambda j:-j['spearman'])
 assert len(checks)==len(d)==121
 print(checks[:2],[q for q in checks if q['date']=='2023-07-06'])
 Path('hawara_qc.json').write_text(json.dumps(dict(fit_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
  note='Red channel of the printed grayscale figure. Map once to native sensor samples by nearest integer. Compare center minus axial neighbors within held squares. This reuses the estimated registration.',
  native=checks),indent=1,allow_nan=False)+'\n')
if __name__=='__main__':run()

