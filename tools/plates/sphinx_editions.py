"""Compare four radar thumbnails across the Italian and English conference frames.
Methods and exposure https://github.com/kravtsovd/giza-radar-check/issues/10#issuecomment-7689100181
Provide the two frames as images at their native resolution. Check captured hashes.
"""
import argparse, hashlib, json
from pathlib import Path
import cv2
import numpy as np

S = Path(__file__).with_name("sphinx_editions_input.json")


def read(f, settings):
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    x = cv2.imread(str(f))
    assert list(x.shape[:2][::-1]) == settings["frame"]
    res = [
        cv2.resize(x[t:b, l:r].astype("f"), (96, 44), interpolation=cv2.INTER_AREA)
        for l, t, r, b in settings["rects"]
    ]
    return dict(digest=digest, original_bytes=digest == settings["sha256"]), res


def vectors(u):
    y = cv2.cvtColor(u.copy(), cv2.COLOR_BGR2GRAY).astype(float)
    g = np.stack([cv2.Sobel(y, cv2.CV_64F, i, 1 - i, ksize=3) for i in (0, 1)], axis=2)

    def unit(a):
        a = a[4:-4, 6:-6].astype(float)
        v = (a - a.mean(axis=(0, 1))).ravel()
        return v / np.linalg.norm(v)

    return unit(u), unit(g)


# keep the full comparison matrix so a good match to a different view cannot count as confirmation.
def compare(x, y):
    u = list(map(vectors, x))
    v = list(map(vectors, y))
    color, gradient = [
        np.einsum("ij,kj->ik", np.array([p[i] for p in u]), np.array([p[i] for p in v]))
        for i in range(2)
    ]
    for i, q in enumerate((color, gradient)):
        ref = np.array([[np.sum(a[i] * b[i]) for b in v] for a in u])
        assert np.isfinite(q).all()
        np.testing.assert_allclose(ref, q, atol=1.0e-12, rtol=0)
    margin = np.array([r[i] - np.delete(r, i).max() for i, r in enumerate(color)])
    return dict(
        color=color.tolist(),
        gradient=gradient.tolist(),
        advantage_color=margin.tolist(),
        pass_each=((np.diag(color) > 0.90) & (np.diag(gradient) > 0.65) & (margin > 0)).tolist(),
    )


def test(a):
    src = json.loads(S.read_bytes())
    i, x = read(a.italian, src["it"])
    e, y = read(a.english, src["en"])
    p = np.array(src["it"]["quoted_m"])
    q = np.array(src["en"]["quoted_m"])
    return dict(
        design=hashlib.sha256(S.read_bytes()).hexdigest(),
        input_it=i,
        input_en=e,
        method=src["plan"],
        same=compare(x, y),
        flip=compare(x, [z[:, ::-1] for z in y]),
        identical_displayed_scores=src["it"]["scores"] == src["en"]["scores"],
        multipliers=(p / q).tolist(),
        scale_length_only=(q * p[0] / q[0]).tolist(),
        head_over_total=dict(italian=p[3] / p[2], english=q[3] / q[2]),
        caveat="These are displayed graphics. A printed size reference for the known Great Sphinx is different from a direct size measurement.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("italian", "english", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    a.out.write_text(json.dumps(test(a), indent=2, allow_nan=False) + "\n")
