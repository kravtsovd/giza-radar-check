"""Numeric provenance for the lecture in Torre del Greco on 24 June 2023.
Publisher index https://corradomalangaexperience.com/articoli/
"""
# Use native embedded pixels and verify the actual PDF revision.
import hashlib
import fitz
import numpy as np

PDF='https://corradomalangaexperience.com/wp-content/uploads/Napoli_2023_pyramidion.pdf'
DOCUMENT='85c80c1eea46f934723063c054aa40bda733c61ce2701bcbfafdafbbcc0ca88a'
LECTURE='https://www.youtube.com/watch?v=21I0oAjEIdk&t=3960s'
COLORS={252:'f53e90f4e55e6c1a144e01b075061e8774fd559b7acd838a39809b8155b594b1',
        268:'cffa66e273848834a3226652259b107b54be830ec1aad46d04890fd80588569b',
        273:'4fe25f86ac14a361efcced3c17e61fa16cf563c46b8627b22175080bb44355f0'}


def arrays(path,refs):
    with path.open('rb') as reader:
        assert hashlib.file_digest(reader,'sha256').hexdigest()==DOCUMENT
    with fitz.open(path) as doc:
        assert len(doc)==99
        found={x[0] for i in range(40,44) for x in doc[i].get_images()}
        assert {252,259,260,261,268,273}<=found and doc[40].get_images()[-1][:2]==(252,255)
        out=[]
        for ref in refs:
            pic=fitz.Pixmap(doc,ref)
            a=np.frombuffer(pic.samples,np.uint8).reshape(pic.height,pic.width,pic.n)
            if ref in COLORS:assert hashlib.sha256(a.tobytes()).hexdigest()==COLORS[ref]
            out.append(a[:,:,0] if pic.n==1 else a)
    return out
