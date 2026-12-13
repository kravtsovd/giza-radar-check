"""Trace the public author announcement to Sound_1.wav. No account is needed.
Run from a network with access to the public post, shortlink, WAV and 2025 snapshot.
Save selected facts only. Dynamic HTML and full headers never enter the record.
"""
# a post date can anchor a link, not the exact contents of that link in the past.
import html,json,re,requests,datetime
from pathlib import Path
from urllib.parse import unquote
from sound import SRC,HASH,digest
POST='https://www.linkedin.com/posts/filippo-biondi-ph-d-52254b40_harmonicsar-activity-7223040678295945216-4C5f'
LINK='https://lnkd.in/danDKjnu'
SNAP='https://web.archive.org/web/20250405191029id_/'+SRC
def inspect(u):
 r=requests.get(u,timeout=35)
 assert r.status_code==200 and len(r.content)==60044
 modified=r.headers.get('x-archive-orig-last-modified',r.headers.get('Last-Modified'))
 assert digest(r.content)==HASH
 return dict(url=u,sha256=HASH,bytes=len(r.content),last_modified=modified)
def run():
 r=requests.get(POST,timeout=20)
 assert r.status_code==200
 s=unquote(html.unescape(r.text))
 assert LINK in s and 'Khafre' in s and 'interpreting radar echoes' in s
 pages=[json.loads(q) for q in re.findall(r'<script[^>]*type="application/ld\+json"[^>]*>(.*?)</script>',r.text,re.S)]
 rec=next(k for k in pages if k.get('@type')=='SocialMediaPosting')
 assert LINK in json.dumps(rec)
 target=requests.get(LINK,timeout=20)
 assert target.status_code==200 and ('href="'+SRC+'"') in html.unescape(target.text)
 now=inspect(SRC)
 old=inspect(SNAP)
 pub=rec['datePublished']
 fact=dict(author_post=POST,date_published=pub,author_role='Publisher claim of an acoustic signature of Khafre inferred from radar echoes',
  short_link=LINK,link_target=SRC,current=now,archive=old,
  limitation='The short link resolves now. The earliest checked archived bytes are from April 2025. No hash for July 2024, scene ID, timebase or calibration accompanies the posting.')
 print(pub,now,old)
 Path('sound_provenance.json').write_text(json.dumps(fact,indent=1)+'\n')
if __name__=='__main__':run()

