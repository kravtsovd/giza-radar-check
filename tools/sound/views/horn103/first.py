"""Review the first 3 seconds missed when two rises shared a bin.
Original 5 s windows stay intact. Source in repeat.py
"""
from repeat import *
from transfer import onset, digest


def run(path, previous):
    x = get(path)
    c = json.loads(previous.read_bytes())
    assert digest(path) == c["sha256"]
    t0 = onset(x[:, 2])
    ahead = extract(x[:, 2], [t0] + [j["t"] for j in c["picks"][:6]])
    q = S.spectrum(x[:, 2], t0 + 0.1)
    compare = [pairs(ahead, ahead, 0, i) for i in range(1, 7)]
    print("extra", t0, q["peaks"][:3], [round(z["minimum"], 4) for z in compare])
    return dict(prior=digest(previous), first=t0, spectrum=q, against_six=compare)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["preview", "previous", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    r = run(a.preview, a.previous)
    if a.verify:
        assert r == json.loads(a.out.read_bytes())
    else:
        a.out.write_text(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n")
