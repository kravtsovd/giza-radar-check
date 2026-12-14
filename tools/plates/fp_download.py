"""Fetch measured 100 Hz FP01 records. See https://doi.org/10.1029/2018JB015498 figure 6.
Use EPOS-France public FDSN, one request at a time. Nothing is resampled.
"""
from pathlib import Path
import datetime as dt
import urllib.request,urllib.error
import hashlib,json,sys,time,os
sta=sys.argv[4] if len(sys.argv)>4 else "FP01"
assert sta in ("FP01","FP02","FP03","FP04")
BASE="https://ws.resif.fr/fdsnws/dataselect/1/query?net=ZU&sta="+sta+"&loc=00&cha=HHZ"
D=Path(sys.argv[1])
D.mkdir(parents=True,exist_ok=True)
def get(start,h):
    end=start+dt.timedelta(hours=h)
    url=BASE+"&start="+start.isoformat()+"&end="+end.isoformat()
    out=D/(start.strftime("%Y%m%dT%H")+"-"+str(h)+".mseed")
    meta=out.with_suffix(".json")
    if meta.exists() and out.exists() and json.loads(meta.read_text())["sha256"]==hashlib.sha256(out.read_bytes()).hexdigest():
        return True
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url,timeout=160)as r:
                if r.status==204:
                    print('no records',start,h,flush=True)
                    return False
                assert r.status==200
                assert 'mseed' in r.headers.get("Content-Type","").lower() or "octet-stream" in r.headers.get("Content-Type","").lower()
                a=r.read(55000000)
                assert len(a)>0 and len(a)%512==0 and a[8:20]==(sta+" 00HHZZU").encode(),a[8:20]
            rec=dict(url=url,stream="ZU."+sta+".00.HHZ",start=start.isoformat(),end=end.isoformat(),sha256=hashlib.sha256(a).hexdigest(),bytes=len(a),utc=dt.datetime.now(dt.timezone.utc).isoformat())
            out.write_bytes(a)
            meta.write_text(json.dumps(rec,indent=1))
            print(start,h,len(a),rec["sha256"][:12],flush=True)
            time.sleep(1.5)
            return True
        except urllib.error.HTTPError as er:
            print('http',er.code,start,h,flush=True)
            if er.code in (403,401,404,429):raise SystemExit(er.code)
            if er.code in (400,413):break
        except (TimeoutError,OSError)as er:
            print(type(er).__name__,start,h,flush=True)
        time.sleep(10*2**attempt)
    if h>1 and not h%2:
        return all([get(start+dt.timedelta(hours=a),h//2)for a in (0,h//2)])
    return False
for day in range(int(sys.argv[2]),int(sys.argv[3])):
    t=dt.datetime(2016,1,15)+dt.timedelta(days=day)
    if not get(t,24):print("gap",day,flush=True)

