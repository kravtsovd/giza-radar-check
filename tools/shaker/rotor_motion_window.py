"""Windowed repeat for the six named acquisitions. No focused image or ephemeris required.
First check the previous 144 blocks using their exact bytes and the old scores.
See issue 30 and rotor_motion_transfer_plan.txt for the selections.
"""
# expose only requested whole pulses to the original scorer, with a single entity tag per object.
import re
from rotor_motion_grid import (ArgumentParser,Path,ET,np,NP,GAP,F,CAND,REFERENCES,URL,ROOT,HERE,groups,
                               describe,read,predict,save,sha,json,hashlib)
from fetch import Reader
PLAN=HERE/'rotor_motion_transfer_plan.txt'
HOST="https://capella-open-data.s3.us-west-2.amazonaws.com/data/"

class Windows:
    def __init__(self,url,directory,local=None):
        assert url.startswith(HOST) and re.fullmatch(r'[0-9A-Za-z_/]+[.]cphd',url[len(HOST):])
        self.url=url
        self.r=Reader(url,local)
        self.directory=directory
        if local:
            self.r.size=local.stat().st_size
        else:
            directory.mkdir(exist_ok=True,parents=True)
            receipt=directory/'size.json'
            if receipt.exists():
                info=json.loads(receipt.read_bytes())
                assert info['url']==url
                self.r.size,self.r.etag=info['size'],info['etag']
        head=self.get(0,1024)
        if not local:
            assert self.r.size and self.r.etag
            save(receipt,dict(size=self.r.size,url=url,etag=self.r.etag))
        assert head.startswith(b'CPHD/1.')
        fmt={k:int(v) for k,v in re.findall(r'(\w+) := (\d+)',head.split(b'\x0c')[0].decode())}
        xb=self.get(fmt['XML_BLOCK_BYTE_OFFSET'],fmt['XML_BLOCK_SIZE'])
        xml=ET.fromstring(xb)
        for el in xml.iter():el.tag=el.tag.split('}')[-1]
        flags=['Global/DomainType','Data/SignalArrayFormat','Data/NumCPHDChannels','Data/Channel/SignalArrayByteOffset']
        assert [xml.findtext(k) for k in flags]==['FX','CI4','1','0']
        pars={x.attrib.get('name',''):x.text for x in xml.findall('CollectionID/Parameter')}
        self.w=int(xml.findtext('Data/Channel/NumSamples'))
        self.n=int(xml.findtext('Data/Channel/NumVectors'))
        self.off=fmt['SIGNAL_BLOCK_BYTE_OFFSET']
        assert self.w*self.n*4==fmt['SIGNAL_BLOCK_SIZE'] and self.off+fmt['SIGNAL_BLOCK_SIZE']<=self.r.size
        stride=int(xml.findtext('Data/NumBytesPVP'))
        assert fmt['PVP_BLOCK_SIZE']==self.n*stride and xml.findtext('Data/Channel/PVPArrayByteOffset')=='0'
        pp=self.get(fmt['PVP_BLOCK_BYTE_OFFSET'],fmt['PVP_BLOCK_SIZE'])
        def col(key,ft='F8'):
            e=xml.find('PVP/'+key)
            assert e.findtext('Format')==ft
            return np.ndarray((self.n,),'>f8' if ft=='F8' else '>i8',pp,8*int(e.findtext('Offset')),strides=(stride,))
        self.t=.5*(col('TxTime')+col('RcvTime'))
        self.valid=col('SIGNAL','I8')==1
        self.amp=col('AmpSF')
        def fixed(key):
            z=col(key)[self.valid]
            assert np.ptp(z)==0
            return float(z[0])
        self.df=fixed('SCSS')
        self.fc=fixed('SC0')+(self.w//2)*self.df
        self.info=dict(url=url,version=pars.get('capella_software_version'),version_sha=pars.get('capella_software_revision'),
             count=self.n,samples=self.w,df=self.df,fc=self.fc,low=fixed('FX1'),high=fixed('FX2'),
             product=xml.findtext('Data/Channel/Identifier'),bytes=self.r.size,etag=self.r.etag,
             metadata_sha=[hashlib.sha256(v).hexdigest() for v in (head,xb,pp)],offset=self.off,stride=stride)
    def get(self,i,n):
        if self.r.local:return self.r.block(i,n)
        name=self.directory/f'{i}-{n}.bin'
        sig=name.with_suffix('.sha256')
        if name.is_file() and sig.is_file():
            data=name.read_bytes()
            assert len(data)==n and hashlib.sha256(data).hexdigest()==sig.read_text().strip()
            return data
        data=self.r.block(i,n)
        name.write_bytes(data)
        sig.write_text(hashlib.sha256(data).hexdigest()+'\n')
        return data
    def __getitem__(self,sl):
        assert sl.step is None and sl.stop-sl.start==NP and 0<=sl.start<sl.stop<=self.n
        return np.frombuffer(self.get(self.off+sl.start*4*self.w,NP*4*self.w),'>i2').reshape(NP,self.w,2)


def assess(day,raw,target):
    url,w,t,valid,amp,carrier,df=raw.url,raw.w,raw.t,raw.valid,raw.amp,raw.fc,raw.df
    rows=[]
    mat=[]
    for i,start in enumerate(groups(t,valid)):
        x,t1,d1,sha1=read(raw,start,w,amp,t)
        y,t2,d2,sha2=read(raw,start+GAP,w,amp,t)
        base=-F/(NP*.5*(d1+d2))*(t2-t1)*w*df/carrier
        z,diff=predict(x,y,base)
        q=z.reshape(2,len(F)//2,-1).mean(axis=1)
        mat.append(q)
        rows.append(dict(start=start,delay=t2-t1,steps=[d1,d2],sha256=[sha1,sha2],
                         dft_error=float(diff),**describe(q.mean(axis=0))))
        if (i+1)%6==0:print(day,i+1,flush=True)
    curves=np.stack(mat)
    scores=curves.mean(axis=1)
    avg=scores.mean(axis=0)
    summary=describe(avg)
    signs=[describe(v) for v in curves.mean(axis=0)]
    wins=[int((scores[:,168+target]>scores[:,168+r]).sum()) for r in REFERENCES if r!=target]
    ok=bool(abs(summary['best']-target/120)<=.03 and all(abs(g['best']-target/120)<=.05 for g in signs)
            and min(wins)>=18 and avg[168+target]>.02)
    print(day,summary["best"],[k["best"] for k in signs],wins,ok,flush=True)
    return dict(source=url,df=float(df),carrier=float(carrier),samples=w,prediction=target/120,rows=rows,
                summary=summary,signs=signs,wins=wins,passed=ok,mean_by_sign=curves.mean(axis=0).tolist())


def check(folder,raw,record,out):
    ref=json.loads(record.read_bytes())['results']
    cases={}
    for day,old in ref.items():
        u=old['source']
        p=(folder if u==URL else raw)/u.split('/')[-1]
        data=Windows(u,None,p)
        result=assess(day,data,round(old['prediction']*120))
        for a,b in zip(old['rows'],result['rows'],strict=True):
            assert a['sha256']==b['sha256'] and a['start']==b['start']
        error=float(np.max(np.abs(np.array(old['mean_by_sign'])-result['mean_by_sign'])))
        assert error<2e-9 and old['passed']==result['passed']
        cases[day]=dict(header=data.info,error=error,blocks=2*len(result['rows']))
    assert len(cases)==3
    save(out,dict(program=sha(Path(__file__)),prior=sha(record),cases=cases))

def run(cache,control,out):
    ref=json.loads(control.read_bytes())
    assert ref['program']==sha(Path(__file__)) and sum(x['blocks'] for x in ref['cases'].values())==144
    pairs=re.findall(r'\]\((https://[^)]+)\) x (5/6|1)\n',PLAN.read_text())
    assert len(pairs)==6
    result=dict(previous=sha(control),program=sha(Path(__file__)),engine=sha(HERE/'rotor_motion_grid.py'),
                plan=sha(PLAN),multipliers=CAND.tolist(),tests=[])
    for u,val in pairs:
        day=u.split('/')[-1].split('_')[5][:8]
        try:
            raw=Windows(u,cache/day)
            print(day,raw.info['version'],raw.w,raw.df,raw.n,flush=True)
            trial=assess(day,raw,100 if val=='5/6' else 120)
            result['tests'].append(dict(day=day,header=raw.info,trial=trial))
        except Exception as problem:
            import traceback
            traceback.print_exc()
            result['tests'].append(dict(day=day,url=u,unavailable=type(problem).__name__))
        save(out,result)

if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    groups_cli=parser.add_subparsers(dest='which',required=True)
    for name,params in [('control',['folder','raw','record','out']),('transfer',['cache','control','out'])]:
        sub=groups_cli.add_parser(name)
        for key in params:sub.add_argument(key,type=Path)
    args=vars(parser.parse_args())
    mode=args.pop('which')
    (check if mode=='control' else run)(**args)

