"""Extract frame numbers for the Khufu illustration check. Supply a local copy of the authors' MOV.
https://www.harmonicsar.com/HarmonicSAR/Pyramid/2022-07-09%2016.05.12%281%29.mov
Use a new working directory. No network, third-party image distribution or image substitutions.
"""
# keyframe indices are distinct from playback times.
from khufu_views import MOV,F,read,write
from pathlib import Path
import hashlib,subprocess,sys,shutil
def run(src):
 with src.open('rb') as f:
  s=hashlib.file_digest(f,'sha256').hexdigest()
 if s!=MOV:raise ValueError('Different movie')
 root=Path('asset')
 root.mkdir(exist_ok=False)
 cmd=['ffmpeg','-nostdin','-v','error','-threads','1','-skip_frame','nokey','-i',str(src),'-map','0:v:0','-vf',r'select=not(mod(n\,2))','-q:v','2','-fps_mode','passthrough','-threads','1','-start_number','0','-n',str(root/'%04d.jpg')]
 subprocess.run(cmd,check=True)
 assert len(list(root.glob('*.jpg')))==251
 shutil.copyfile(F/'base_seeds.json','base_seeds.json')
 if (F/'khufu_metric.json').exists():
  r=read(F/'khufu_metric.json')
  diff=[i for i,v in r['poses'].items() if v['jpeg_sha256']!=hashlib.sha256((root/('%04d.jpg'%(int(i)//2))).read_bytes()).hexdigest()]
  print('Changed JPEG encodings',diff)
if __name__=='__main__':run(Path(sys.argv[1]))

