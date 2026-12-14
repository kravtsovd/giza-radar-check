"""Re-read the printed integer tables in Alvarez et al., Science (1970), pp. 836-837.

Supply both original PDFs. This tool is optional. The counts and the scientific
checks work separately with just the CSV. No network calls or residual-based
corrections are made. The two PDFs are scans of the SAME measurement.
"""
# Fix the print coordinates to verified scan bytes. No model output goes into the digit reader.
import argparse
import csv
import hashlib
import json
from pathlib import Path
import cv2
import fitz
import numpy as np
cv2.setNumThreads(1)
SOURCES=[
 ("https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf", "464208edab8eb9755b3a8014df3a41da0c5b076c3663e8a93e0220908d76d7af"),
 ("https://ftp.bartol.udel.edu/gaisser/talks/ICRC2007/alvarez%20in%20science.pdf", "78479260e4e5507f92db5be178d79d0057482bfc36eaa56f2917ad21e0b5cded")]
HASHES=["e26ca47ac7d97f22579236d0a7b68f3e3c085542043241562cc556f699412ad8",
        "ff8bce0aacaa6267fcc291088e6dcc50644eca85749a6f728ff30d527c311857",
        "652e456eb81bc93aee23bb5133cee67414702e295c3c7d8311f7dc5c31b82bc2"]
def extract(pdf,page,expected):
    with fitz.open(pdf) as doc:
        p=fitz.Pixmap(doc,doc[page-1].get_images()[0][0])
        assert p.n==1 and hashlib.sha256(p.samples).hexdigest()==expected
        return (np.frombuffer(p.samples,np.uint8).reshape(p.height,p.width)<127).astype(np.uint8)

# Each string is a manual read of a whole row. Indices start at 0 in the top left.
examples={
(0,5):"5 44 112 173 269 315 456 577 737 899 1010 1103 1068 1234 1271 1322 1263 1249 1080 1040 807 680 555 478 385 300 210 156 61 3",
(0,6):"11 67 163 219 364 400 561 682 936 1092 1206 1208 1480 1441 1516 1573 1551 1509 1316 1267 1045 825 759 566 507 448 288 216 98 4",
(0,7):"16 93 201 288 397 465 681 832 1013 1228 1358 1413 1486 1661 1598 1720 1660 1679 1463 1467 1240 1009 834 732 639 553 446 268 161 10",
(0,8):"23 132 256 359 442 562 716 935 1078 1311 1520 1434 1651 1808 1761 1847 1795 1792 1603 1511 1351 1283 1090 896 728 707 542 368 183 14",
(1,4):"2 24 63 117 179 224 326 429 549 685 806 823 927 969 985 1034 986 942 845 820 662 531 411 311 220 181 125 73 30 2",
(1,5):"5 49 110 182 262 316 444 573 721 889 1029 1041 1177 1226 1237 1292 1239 1190 1070 1044 862 699 549 438 339 298 215 137 66 5",
(1,6):"7 71 150 242 341 407 560 708 883 1082 1242 1250 1398 1451 1496 1568 1469 1410 1270 1249 1041 859 693 584 473 422 315 211 107 8",
(1,7):"11 99 192 297 413 478 653 820 1017 1230 1420 1418 1586 1666 1673 1757 1672 1607 1445 1427 1200 1012 889 743 613 561 427 292 150 12",
}
def columns(t,r,c,scan):
 if t==0:
  x=[40,128,215,302,390,477,564,652,741,829,916,1004,1091,1178,1265,1352,1440,1527,1619,1706,1793,1881,1968,2056,2144,2231,2319,2406,2493,2580][c]
  if scan: return 630+40.8+87.72*c+5.9*(c>=18)-.062*(r-7),1612+19+34.47*r-.0067*x+.0000026*x*x,17.75,29
  return 449+x+0.135*(r-14),1419+21+33.96*r-.00495*x,17.65,27
 if t==1:
  x=[30,112,194,276,359,441,525,609,690,776,859,941,1024,1106,1189,1271,1361,1444,1526,1608,1690,1773,1855,1939,2021,2103,2186,2268,2350,2431][c]
  if scan: return 726+31.5+82.94*c+7.6*(c>=16)-.062*(r-7),3382+15.3+32.47*r-.0030*x+.0000008*x*x,16.8,27
  return 552+x+.095*(r-14),3167+17+32.03*r-.00495*x,16.65,25

def glyph(t,r,c,a,scan):
 x,y,d,h=columns(t,r,c,scan)
 # find spacing via vertical mass minima between printing columns
 row=a[round(y)-h//2:round(y)+h//2+1]
 p=row.sum(axis=0).astype(float)
 if (t,r) in ((1,14),(0,14)):p-=p.min()
 centers=x+np.arange(-3,1)*d
 edges=np.append(centers-d/2,x+d/2)
 edges=np.rint(edges).astype(int)
 inds=edges[:,None]+np.arange(-4,5)
 v=p[inds]+.17*(inds-edges[:,None])**2+0.21*(p[inds-1]+p[inds+1])
 edges=inds[np.arange(5),np.argmin(v,1)]
 g=[]
 for j in range(4):
  if c==0 and j<2 or c in (15,) and j==0 and r<3:
   b=np.zeros((h,16),np.uint8)
  else:
   b=row[:,edges[j]:edges[j+1]].copy()
  if b.sum()<26 or np.max(b.sum(1))<=2: g.append(np.zeros((24,16),np.float32)); continue
  rr,cc=np.nonzero(b)
  t0,t1=np.quantile(rr,[.024,.976]).round().astype(int)
  c0,c1=np.quantile(cc,[.024,.976]).round().astype(int)
  if (t1-t0)<9 or (c1-c0)<4:g.append(np.zeros((24,16),np.float32));continue
  bb=b[t0:t1+1,c0:c1+1]
  g.append(cv2.resize(bb.astype(np.float32),(16,24),interpolation=cv2.INTER_AREA))
 return np.stack(g)
def counts(a,scan):
 X=np.stack([glyph(t,r,c,a,scan) for t in range(2) for r in range(30) for c in range(30)]).reshape(2,30,30,4,24,16)
 labs="0123456789 "
 tr=[]; te=[]
 for (t,r),s in examples.items():
  nums=s.split();assert len(nums)==30
  for c,k in enumerate(nums):
   for j,ch in enumerate(k.rjust(4)):
    tr.append((t,r,c,j));te.append(labs.index(ch))
 x=X.reshape(-1,384)
 idc=np.ravel_multi_index(np.array(tr).T,(2,30,30,4))
 y=np.array(te)
 cc=[]
 for i in range(11):
  bank=x[idc[y==i]]
  D=(x*x).sum(1)[:,None]+(bank*bank).sum(1)[None,:]-2*np.einsum('ij,kj->ik',x,bank)
  cc.append(np.partition(D,3,axis=1)[:,:3].mean(1))
 sc=np.array(cc).T
 top=sc.argsort(1)
 assert np.isfinite(sc).all()
 vals=top[:,0].reshape(2,30,30,4)
 assert np.sum(top[idc,0]!=y)==0
 V=np.array([''.join(labs[j] for j in v) for v in vals.reshape(-1,4)]).reshape(2,30,30)
 return np.array([int(k.replace(' ','') or '0') for k in V.flat]).reshape(2,30,30)

# Fig. 10 and 11 were set separately. Row 0 of each is blank.
ys=[[0,5098,5141,5184,5226,5268,5310,5352,5394,5437,5479,5522,5563,5605,5647,5690,5731,5773,5814,5856,5898,5939,5980,6022,6063,6105,6147,6188,6229,6268],
[0,871,914,958,1002,1046,1090,1134,1178,1222,1267,1310,1353,1397,1440,1483,1527,1571,1614,1657,1701,1744,1788,1831,1874,1918,1962,2006,2049,2090]]
# x=753 + 84.3*r, other scan print stretched
xs=[[753,838,922,1006,1090,1175,1259,1343,1428,1512,1597,1681,1765,1849,1933,2019,2102,2187,2271,2356,2440,2524,2608,2692,2776,2860,2944,3029,3114,3197],
[2177,2265,2353,2441,2529,2616,2704,2792,2880,2969,3056,3144,3233,3321,3408,3497,3584,3673,3761,3849,3938,4026,4114,4203,4291,4380,4468,4557,4645,4733]]
def crop(t,r,c,imgs):
 if r==0:return np.zeros((35,52),np.uint8)
 return imgs[t][ys[t][r]-17:ys[t][r]+18,xs[t][c]-35:xs[t][c]+17]
def residual_digit(t,r,c,imgs):
 q=crop(t,r,c,imgs)
 a=q[:,20:51].copy()
 b=q[10:27,3:19].sum()
 if a.sum()<49:return np.zeros((30,22),np.float32),b
 rr,cc=np.nonzero(a)
 t0,t1=np.quantile(rr,[.025,.975]).round().astype(int)
 c0,c1=np.quantile(cc,[.025,.975]).round().astype(int)
 return cv2.resize(a[t0:t1+1,c0:c1+1].astype(np.float32),(22,30),interpolation=cv2.INTER_AREA),b
def printed(imgs):
 output=[]
 for t in [0,1]:
  G=[residual_digit(t,r,c,imgs) for r in range(30) for c in range(30)]
  X=np.array([i[0] for i in G])
  g=X.reshape(-1,660)
  signs=np.array([i[1] for i in G])
  training={4:"101011",5:"010100101012301",6:"1",7:"111111100020302",14:"111010",15:"11102",16:"110021",17:"002131011110013"}
  examples=[[(r,c) for r,seq in training.items() for c,k in enumerate(seq) if k==v] for v in '0123']
  scores=[]
  for e in examples:
   refs=g[[30*r+c for r,c in e]]
   D=(g*g).sum(1)[:,None]+(refs*refs).sum(1)[None,:]-2*np.einsum('ij,kj->ik',g,refs)
   scores.append(np.partition(D,2,axis=1)[:,:2].mean(1))
  values=np.argmin(scores,axis=0)
  values[signs>(32 if t==0 else 20)]*=-1
  values[g.sum(1)<1]=-99
  output.append(values.reshape(30,30))
 return np.array(output)

# Eight audited count cells supersede the first scan's OCR. A line touches Fig. 9 row 14.
# At the damaged Fig. 8 position both readers used the lower loop and compared surviving ink.
PICKS=[[0,1,17,83],[0,1,21,12],[0,19,17,1581],[1,0,28,0],[1,0,29,0],[1,11,7,1013],[1,15,14,1535],[1,29,15,9]]
SHADED=[[0,3,2,1,2],[2,6,6,6,5],[2,0,4,3,2]]

def read(mit,delaware,dest):
    for i,p in enumerate((mit,delaware)):
        if hashlib.sha256(p.read_bytes()).hexdigest()!=SOURCES[i][1]:
            raise ValueError('Need exact edition '+SOURCES[i][0])
    scans=[extract(mit,5,HASHES[0]),extract(delaware,6,HASHES[1]),extract(delaware,7,HASHES[2])]
    a,b=counts(scans[0],0),counts(scans[1],1)
    ink=printed(scans[1:])
    disagreements=set(map(tuple,np.argwhere(a!=b)))
    assert len(disagreements)==50
    for t,i,j,v in PICKS:
        assert (t,i,j) in disagreements
        a[t,i,j]=v
    # Every disputed or shaded glyph was compared visually on both editions.
    # Halftone dots interfere with the OCR in the center of Fig. 11.
    ink[1,14:17,5:10]=SHADED
    ink[1,23,2]=2
    def number(t,i,j):
        if t==0 and (i,j)==(1,22):return 'dot1'
        if t==0 and (i,j) in [(1,21),(3,20)]:return '-0'
        v=ink[t,i,j]
        return '' if v==-99 else str(v)
    with dest.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['row','col','observed','predicted','printed_deviation','chamber_illustration','count_review'])
        for i,j in np.ndindex(30,30):
            flag=[]
            for t in (0,1):
                if (t,i,j) in disagreements: flag.append('review'+str(8+t))
            if (i,j)==(19,17):flag.append('damaged8_alt1591')
            if (i,j)==(15,14):flag.append('damaged9')
            w.writerow([i,j,*a[:,i,j],number(0,i,j),number(1,i,j),' '.join(flag)])
    print(dest.name,hashlib.sha256(dest.read_bytes()).hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mit',type=Path)
    p.add_argument('delaware',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    read(args.mit,args.delaware,args.output)

