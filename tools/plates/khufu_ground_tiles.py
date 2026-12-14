"""Verify the reference mosaic for the left-panel directions. No tiles redistributed.
The Esri Wayback release and bounds are fixed in khufu_ground.py. Respect provider terms.
"""
# distinguish source image pixels from JPEG encoding.
from khufu_ground import TILE_ROW,TILE_COLUMN,TILE_BASE,HERE
from PIL import Image
from pathlib import Path
from urllib.request import urlopen
import io,sys,hashlib,json,time
def check(directory):
    directory.mkdir(exist_ok=True,parents=True)
    mosaic=Image.new('RGB',(768,768))
    result=[]
    for j in range(3):
        for i in range(3):
            r,c=TILE_ROW+j,TILE_COLUMN+i
            path=directory/f'{r}-{c}.jpg'
            url=TILE_BASE+f'/{r}/{c}'
            if not path.exists():
                with urlopen(url,timeout=12) as response:
                    assert response.status==200
                    data=response.read(1000000)
                im=Image.open(io.BytesIO(data))
                im.verify()
                assert im.size==(256,256)
                path.write_bytes(data)
                time.sleep(.4)
            raw=path.read_bytes()
            im=Image.open(io.BytesIO(raw)).convert('RGB')
            assert im.size==(256,256)
            result.append(dict(row=r,col=c,sha256=hashlib.sha256(raw).hexdigest()))
            mosaic.paste(im,(i*256,j*256))
    prior=json.loads((HERE/'khufu_ground.json').read_bytes())['source']['optical_mosaic_jpeg_sha256']
    matches=[]
    rotated=mosaic.transpose(Image.Transpose.ROTATE_90)
    for name,view in [('north_up',mosaic),('north_left',rotated)]:
        for q in (75,80,85,88,90,91,92,93,94,95,96,97,98,99,100):
            fp=io.BytesIO()
            view.save(fp,format='JPEG',quality=q)
            sha=hashlib.sha256(fp.getvalue()).hexdigest()
            if sha==prior:matches.append([name,q])
    rotated.save(directory/'north_left.png')
    info=dict(matches=matches,north_left_sha256=hashlib.sha256(rotated.tobytes()).hexdigest(),tiles=result)
    (directory/'check.json').write_text(json.dumps(info,indent=1)+'\n')
    print(info['matches'],info['north_left_sha256'])
if __name__=='__main__':check(Path(sys.argv[1]))
