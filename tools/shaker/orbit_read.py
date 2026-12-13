"""Read only historic orbit entries needed by the two published checks.

The archive is documented at https://huggingface.co/datasets/oxzoid/space-track-tle-history .
This driver reads range slices from public Parquet and writes derived elements
for the named missions and dates. The server must honor exact byte ranges.
"""
from pathlib import Path
import argparse
import io
from datetime import date,timedelta
import hashlib
import json
import time

import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
import requests

PUBLIC='https://huggingface.co/datasets/oxzoid/space-track-tle-history/resolve/main/data/tle_{}.parquet'
SIZES={2021:761333050,2022:861096390}
CATS=[44873,51444,31598,32376,33412,37216]
GIZA=[[1,"2021-10-28","RD",6,"HH"],[2,"2021-11-13","RD",6,"HH"],[3,"2021-10-27","RD",8,"HH"],[4,"2021-11-12","RD",8,"HH"],[5,"2021-07-24","RA",39,"HH"],[6,"2021-08-09","RA",39,"HH"],[7,"2022-02-25","LD",46,"VV"],[8,"2021-11-16","RD",48,"HH"],[9,"2022-02-22","RD",48,"VV"],[10,"2022-02-16","RA",48,"VV"],[11,"2022-03-25","RD",48,"VV"],[12,"2022-04-26","RD",48,"VV"]]
VOLCANO='2022-01-17'


def sha(b):
    return hashlib.sha256(b).hexdigest()


def download(year,lo,hi):
    # a server ignoring Range would transfer an entire year. Check every response before reading.
    for retry in range(4):
        try:
            with requests.get(PUBLIC.format(year),headers={'Range':f'bytes={lo}-{hi-1}'},stream=True,timeout=(8,50)) as r:
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {lo}-{hi-1}/{SIZES[year]}':
                    raise ValueError('HTTP or unexpected archive size',r.status_code)
                buf=r.content
                if len(buf)!=hi-lo:raise ValueError('incomplete')
                return buf
        except (ValueError,requests.RequestException) as why:
            print(year,lo,hi,'retry',retry,type(why).__name__,flush=True)
            if retry==3:raise RuntimeError('failed to get exact range') from None
            time.sleep(2+retry)


class Segment(io.RawIOBase):
    def __init__(self,start,b,footer,total):
        super().__init__()
        self.at=0
        self.start=start
        self.b=b
        self.footer=footer
        self.total=total
    def seek(self,n,whence=0):
        self.at=n+([0,self.at,self.total][whence])
        return self.at
    def tell(self):return self.at
    def seekable(self):return True
    def readable(self):return True
    def read(self,n=-1):
        j=self.at
        for a,b in [(0,b'PAR1'),(self.start,self.b),(self.total-len(self.footer),self.footer)]:
            if a<=j and j+n<=a+len(b):
                self.at+=n
                return b[j-a:j-a+n]
        raise ValueError((j,n))


def info(year):
    n=SIZES[year]
    footer=download(year,n-196608,n)
    assert footer[-4:]==b'PAR1'
    return footer,pq.read_metadata(pa.BufferReader(b'PAR1'+footer))


def first_byte(c):
    return c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset


def selected(year,s):
    dates=[date.fromisoformat(f) for f in [VOLCANO]+[v[1] for v in GIZA] if f.startswith(str(year))]
    include=[]
    for i in range(s.num_row_groups):
        g=s.row_group(i)
        cats,epoch=[g.column(j).statistics for j in [0,1]]
        if not any(cats.min<=k<=cats.max for k in CATS):continue
        if not any(epoch.min.date()-timedelta(days=3)<=d<=epoch.max.date()+timedelta(days=3) for d in dates):continue
        include.append(i)
    return dates,include


def one(year,footer,s,i,dates):
    g=s.row_group(i)
    assert g.column(0).path_in_schema=='norad_id' and g.column(1).path_in_schema=='epoch'
    a=first_byte(g.column(0))
    b=first_byte(g.column(2))
    end=first_byte(g.column(g.num_columns-1))+g.column(g.num_columns-1).total_compressed_size
    if i+1<s.num_row_groups:
        end=first_byte(s.row_group(i+1).column(0))
    def db(data):
        return pq.ParquetFile(Segment(a,data,footer,SIZES[year]),metadata=s,pre_buffer=False)
    header=download(year,a,b)
    table=db(header).read_row_group(i,columns=['norad_id','epoch'],use_threads=False)
    loc=pc.indices_nonzero(pc.is_in(table[0],value_set=pa.array(CATS,type=table[0].type)))
    timing=table.take(loc)[1].to_pylist()
    keep=[j.as_py() for j,t in zip(loc,timing) if min(abs((d-t.date()).days) for d in dates)<=3]
    body=header
    near=[]
    if keep:
        body=header+download(year,b,end)
        near=db(body).read_row_group(i,use_threads=False).take(keep).to_pylist()
        for x in near:
            assert x['norad_id'] in CATS
            x['epoch']=x['epoch'].isoformat()
    return dict(year=year,group=i,dataset=PUBLIC.format(year),span=[a,a+len(body)],sha256=sha(body),near=near)


def main(year,out,inspect,which):
    footer,meta=info(year)
    dates,groups=selected(year,meta)
    print(year,len(groups),meta.num_row_groups,groups,flush=True)
    if inspect:return
    out.mkdir(parents=True,exist_ok=True)
    for i in groups:
        if which is not None and i not in which:continue
        path=out/f'orbit_{year}_{i:03d}.json'
        if path.exists():
            x=json.loads(path.read_text())
            assert x['year']==year and x['group']==i
            continue
        x=one(year,footer,meta,i,dates)
        part=path.with_suffix('.partial')
        part.write_text(json.dumps(x,separators=(',',':'),allow_nan=False)+'\n')
        part.replace(path)
        print(year,i,len(x['near']),x['span'][1]-x['span'][0],x['sha256'][:16],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--years',nargs='+',type=int,choices=SIZES,default=[2022,2021])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--inspect',action='store_true')
    p.add_argument('--groups',nargs='+',type=int)
    a=p.parse_args()
    for year in a.years:main(year,a.out,a.inspect,a.groups)
