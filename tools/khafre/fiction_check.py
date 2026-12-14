"""Check the provenance of two apparent independent observations rather than taking snippets at face value."""
import argparse
from html.parser import HTMLParser
from pathlib import Path
import re
import hashlib
import json
from urllib.request import urlopen
from datetime import datetime, timezone

HOST = "https://theyburied.com/"
ITEMS = {
    "about": ["satire", "fiction", "none of the events happened", "none of the documents exist"],
    "vault/PX-1912": ["invented for a fictional newspaper", "four raw satellite radar passes"],
    "article/khafre-shafts-radar": [
        "611 metres",
        "2 august",
        "four hours and nine minutes",
        "384 metres",
    ],
    "article/muons-agree-within-two-metres": ["fourteen", "214 days", "eight", "1.8 metres"],
}


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ignore = 0
        self.text = []
        self.links = []
        self.videos = 0

    def handle_starttag(self, name, attrs):
        if name in ("script", "style"):
            self.ignore += 1
        if name == "video":
            self.videos += 1
        if name == "a":
            href = dict(attrs).get("href") or ""
            if href == "/about" or re.fullmatch(r"/vault/PX-[0-9]+", href):
                self.links.append(href)

    def handle_endtag(self, name):
        if name in ("script", "style"):
            self.ignore -= 1

    def handle_data(self, value):
        if not self.ignore:
            self.text.append(value)


def read(path, words):
    with urlopen(HOST + path, timeout=20) as src:
        code = src.status
        raw = src.read(3_000_000)
    assert code == 200 and 0 < len(raw) < 3_000_000
    page = Page()
    page.feed(raw.decode())
    page.close()
    words_found = " ".join(" ".join(page.text).lower().split())
    assert all(w in words_found for w in words), [w for w in words if w not in words_found]
    if path.startswith("article/"):
        assert "/vault/PX-1912" in page.links and "/about" in page.links
    return dict(
        url=HOST + path,
        http=code,
        version=hashlib.sha256(raw).hexdigest(),
        phrases_present=words,
        relevant_links=sorted(set(page.links)),
        html_video_tags=page.videos,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    dest = p.parse_args().out
    result = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        pages=[read(x, w) for x, w in ITEMS.items()],
        conclusion="Fiction. Both stories link to the same invented record. Do not treat either as a measurement, video, independent author statement or observed depth.",
        scope="Live text checks on four pages. A reader count can change the hash. The finding rests on the explicit disclaimers. The element count alone could never disprove the existence of a recording.",
    )
    print([p["http"] for p in result["pages"]])
    dest.write_text(json.dumps(result, indent=2) + "\n")
