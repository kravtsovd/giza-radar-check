"""Screen saved caption cues for spatial-resolution language around radar imaging."""
from collections import Counter
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent
WHO = re.compile(r"biondi|malanga|seyfzadeh|\bmanu\b|بيوندي|بيوندى|بوندي|مالانغ|مالانج|خوفو.{0,15}رادار|khafre project|khnum.?khufu", re.I)
CONTEXT = re.compile(r"radar|\bsar\b|cosmo|iceye|capella|doppler|focalizz|resoluc|risoluz|sub.?apert|sotto\s*apert|azimuth|pixel|صورة|تصوير|رادار", re.I)
RES_WORD = re.compile(r"\bresolution\w*|resoluc\w*|risoluz\w*|\bpixel\w*|voxel\w*|rayleigh|\bfwhm\b|seno cardinale|\bsinc\b|risolv\w*|point spread|دقة|الدقه|بكسل|بيكسل|الاستبانة", re.I)
NUMBER = re.compile(r"\b(?:\d+(?:[.,]\d+)?|ottanta|cinquant[ae]|venticinque|cinque|sessanta|centosessanta|un|mezzo|met[aà]|five|eighty|half|one|two|[٠-٩]+|خمسة|ثمانين)\s*(?:centimetr\w*|cm\b|millimetr\w*|mm\b|metri\b|metre\w*|metro\b|meter\w*|m\b|pixel\w*|بكسل|ميلي\s*متر|ملليمتر|سنتمتر|سنتيمتر|متر|سم)\b", re.I)
METHOD = re.compile(r"sotto\s*apertur|suddivid.*apertur|sub.?apertur|range resolution|azimuth resolution|risoluzion.*azim|apertur.*risoluzion|synthetic aperture|wavenumber|quarter.?wavelength|pixel spacing|\blongitudinal\b|passaggio singolo|single pass", re.I)

def scan():
    counts = Counter()
    for path in sorted((ROOT / "readings").glob("*.json")):
        obj = json.loads(path.read_text())
        counts["total"] += 1
        record = obj["record"]
        cues = obj["cues"]
        name = f"{record.get('title','')} {record.get('channel','')}"
        who = bool(WHO.search(name))
        is_arabic = str(record.get("language","")).startswith("ar")
        if not who and not is_arabic:
            continue
        counts["principal_title_or_arabic"] += 1
        counts["arabic"] += is_arabic
        last_time = -100
        for index, (time, duration, line) in enumerate(cues):
            around = cues[max(0,index-2):index+4]
            context = " ".join(row[2] for row in around)
            numeric = NUMBER.search(context)
            method = METHOD.search(context)
            if not RES_WORD.search(line) or not CONTEXT.search(context) or not (numeric or method):
                continue
            if time-last_time < 16:
                continue
            last_time = time
            counts["candidates"] += 1
            yield (path.stem, time, name[:105], context[:900])
    print("COUNTS", counts)

if __name__ == "__main__":
    for entry in scan():
        print(*entry,sep=" | ")
