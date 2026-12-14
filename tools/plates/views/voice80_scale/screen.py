"""List saved-caption windows that may discuss converting Khafre depth scales."""
from collections import Counter
import json
from pathlib import Path
import re
import sys

WHO = re.compile(r"biondi|malanga|seyfzadeh|armando\s+me[iy]|khafre research project|بيوندي|مالانغ[اا]?|مالانج|б[ььи]онди|маланг[аи]",re.I)
HEIGHT = re.compile(r"(?<!\d)137(?!\d)|centotrentasette|cento\s*trenta\s*sette|one hundred (?:and )?thirty.seven|م[ائ]ة وسبعة وثلاثون|1[.]?37\s*m",re.I)
EARLY = re.compile(r"(?<!\d)648(?!\d)|(?<!\d)6[.,]48(?!\d)|seicento\s*quaranta\s*otto|seis[cç]entos?\s+quarenta\s+e?\s*oito|seis[cç]ientos?\s+cuarenta\s+y\s+ocho|six hundred (?:and )?forty.eight|[٦6][٤4][٨8]",re.I)
LATE = re.compile(r"(?<!\d)(?:1[.,\s]?200|1[.,\s]?250|1[.,\s]?300|1[.,]2)(?!\d)|mille\s*(?:due|tre)\s*cento|thousand (?:two|three) hundred|twelve hundred|mil\s+doscientos|mil\s+duzentos|ألف ومائتي|[١1][٢2][٠0][٠0]",re.I)
SCALE = re.compile(r"proporzion|rapport[oia]|calibr[a-z]*|taratur|rapportar|rapporzione|scalatura|\bscal[ae]\b|rescal|pixel|scala[sz]?[aeo]|regola del tre|rule of three|scale factor|ratio|proporci|éc[h]ell|escal[aao]|масштаб|معاير|مقياس|نسب",re.I)
MATERIAL = re.compile(r"velocit[àa]|velocidades?|vitesse|velocity|speed of|propagaz|goes faster|veloce|sismiche|sedimen|calcar[ei]|granito|arenaria|granite|limestone|stratific|stratigraphy|earth materials|elasticit|density|densit|substrat|fonon|phonon|سرعة|الصوت|скорост[ьи]|плотност",re.I)
DEPTH = re.compile(r"profon[dt]|depth|deep|profund|sotto(?:terra| il suolo| la piramid)|below ground|bedrock|sottosuolo|terra|profondità|عمق|глубин",re.I)
REASON = re.compile(r"correz|corregg|sbagli|misurat[oae]|approssim|stim[ae]|calcol|limit[eia]|different|cambia|dipend|higher|uncertain|attenua|varia|arbitr|normaliz|origin|referenc|punto zero|quota|datum|dalla base|dal piano|livello del terreno|nuov[ao]",re.I)
RATIO = re.compile(r"1\s*[:/→]\s*3|un[o]? a tre|tre volt|tripl|three times|one to three|una? (?:centimetr[oi]|cm).{1,95}(?:tre|3)\s*(?:centimetr[oi]|cm)",re.I)

def find_all(path):
    counts=Counter()
    for p in sorted(path.glob("*.json")):
        doc=json.loads(p.read_text())
        r=doc["record"]
        if not ("20250101" <= (r.get("date") or "0") <= "20261213"):
            continue
        counts["dated_files"]+=1
        title=r.get("title","")
        who=bool(WHO.search(f"{title} {r.get('channel','')}"))
        counts["principal_named_files"]+=who
        tags=[]
        cues=doc["cues"]
        if not cues: continue
        for i,(sec,_,line) in enumerate(cues):
            early=EARLY.search(line)
            late=LATE.search(line)
            height=HEIGHT.search(line)
            ratio=RATIO.search(line)
            material=who and MATERIAL.search(line)
            if not (early or late or height or ratio or material):
                continue
            local=" ".join(s for t,_,s in cues[max(0,i-10):i+12] if abs(sec-t)<70)
            if not (DEPTH.search(local) or (who and SCALE.search(local) and (late or height or ratio))):
                continue
            flags=[]
            if early and (SCALE.search(local) or LATE.search(local) or HEIGHT.search(local)):
                flags.append("early")
            if late and (SCALE.search(local) or MATERIAL.search(local) or EARLY.search(local) or HEIGHT.search(local)):
                flags.append("late")
            if height and (LATE.search(local) or EARLY.search(local) or SCALE.search(local)):
                flags.append("height")
            if ratio and (SCALE.search(local) or HEIGHT.search(local)) and MATERIAL.search(local):
                flags.append("ratio")
            if material and SCALE.search(local) and REASON.search(local):
                flags.append("material_explanation")
            if flags: tags.append((sec,flags))
        groups=[]
        for sec,flags in tags:
            if groups and sec-groups[-1][1]<=50:
                groups[-1][1]=sec
                groups[-1][2].update(flags)
            else:
                groups.append([sec,sec,set(flags)])
        for lo,hi,flags in groups:
            if not who and flags <= {"material_explanation"}: continue
            w=" ".join(s for t,_,s in cues if lo-22<=t<=hi+22)
            if not who and not (EARLY.search(w) or HEIGHT.search(w) or WHO.search(w)):
                continue
            counts["windows"]+=1
            yield (p.stem,r.get("date"),r.get("language"),who,lo,hi,sorted(flags),title[:110],w[:1600])
    print("COUNTS",dict(counts),file=sys.stderr)

if __name__=="__main__":
    for rec in find_all(Path(sys.argv[1])):
        print(json.dumps(rec,ensure_ascii=False))
