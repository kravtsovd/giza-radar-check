"""Compare display pixels only. Run from the repo with its .venv/bin/python."""
import hashlib
import json
from pathlib import Path

import fitz
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize
from scipy.signal import correlate

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "detail"
FIGURES = {
    6: 67, 9: 79, 10: 84, 11: 85, 12: 89, 13: 88, 14: 90,
    15: 158, 16: 160, 17: 159, 18: 157, 19: 156, 20: 164,
    21: 163, 22: 166, 23: 165, 24: 171, 25: 174, 26: 173, 27: 172,
}
VIDEO = {
    "spoleto_upper": ("JUdocRQ7NyQ", 2874, (1045, 170, 1446, 385)),
    "spoleto_lower": ("JUdocRQ7NyQ", 2874, (1047, 390, 1452, 603)),
    "spoleto_other": ("JUdocRQ7NyQ", 2941, (978, 90, 1619, 426)),
    "january_upper": ("bhaz6vd4nSI", 7357, (1502, 678, 1768, 819)),
    "january_lower": ("bhaz6vd4nSI", 7357, (1502, 824, 1768, 965)),
    "january_other": ("bhaz6vd4nSI", 7393, (1493, 646, 1764, 789)),
    "january_later": ("bhaz6vd4nSI", 7408, (1183, 684, 1789, 1002)),
}
GRID = (100, 84)
FRACTIONS = tuple(np.linspace(0.30, 1.0, 15))
ORIENTATIONS = ("xy", "-xy", "x-y", "-x-y", "yx", "-yx", "y-x", "-y-x")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def orientation(image, index):
    result = image.transpose(Image.Transpose.TRANSPOSE) if index >= 4 else image
    if index % 2:
        result = result.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if index % 4 >= 2:
        result = result.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    return result


def tone(rgb):
    return 0.50 * rgb[..., 0] + 0.37 * rgb[..., 1] - 0.13 * rgb[..., 2]


def banded(data, sigma=2.0):
    return data - gaussian_filter(data, sigma)


def coarse_band(data):
    return gaussian_filter(data, 1.0) - gaussian_filter(data, 6.0)


def raster(image, size=GRID):
    return np.asarray(image.convert("RGB").resize(size, Image.Resampling.LANCZOS), dtype=float)


def train_mask(shape):
    h, w = shape
    ys, xs = np.indices(shape)
    interior = (xs >= 2) & (xs < w - 2) & (ys >= 2) & (ys < h - 2)
    fit = ((4 * xs // w + 4 * ys // h) % 2 == 0) & interior
    return fit, interior & ~fit


def ncc(a, b, mask):
    av, bv = a[mask], b[mask]
    av = av - av.mean()
    bv = bv - bv.mean()
    den = np.linalg.norm(av) * np.linalg.norm(bv)
    return float(np.dot(av, bv) / den) if den else 0.0


def nn(source, source_squared, template, mask):
    weights = mask.astype(float)
    kernel = (template - template[mask].mean()) * weights
    cross = correlate(source, kernel, mode="valid", method="fft")
    total = correlate(source, weights, mode="valid", method="fft")
    squared = correlate(source_squared, weights, mode="valid", method="fft")
    scale = np.maximum(squared - total * total / mask.sum(), 1e-6)
    energy = max(np.linalg.norm(kernel), 1e-6)
    return cross / (np.sqrt(scale) * energy)


def shortlist(query, sources):
    proposals = []
    for fx in FRACTIONS:
        for fy in FRACTIONS:
            width, height = (round(GRID[0] * fx), round(GRID[1] * fy))
            template = coarse_band(tone(raster(query, (width, height))))
            train, _ = train_mask(template.shape)
            proposals.append((template, train, width, height))
    results = {}
    for key, item in sources.items():
        options = []
        for variant in range(len(ORIENTATIONS)):
            candidate = orientation(item, variant)
            signal = coarse_band(tone(raster(candidate)))
            signal_squared = signal * signal
            for template, train, width, height in proposals:
                scores = nn(signal, signal_squared, template, train)
                loc = np.unravel_index(np.argmax(scores), scores.shape)
                y, x = (int(coord) for coord in loc)
                rect = (x / GRID[0], y / GRID[1], (x + width) / GRID[0], (y + height) / GRID[1])
                options.append((float(scores[loc]), variant, rect))
        seeds = []
        for score, variant, rect in sorted(options, reverse=True):
            if all(variant != prior_variant or max(abs(a - b) for a, b in zip(rect, prior_rect)) > 0.06
                   for _, prior_variant, prior_rect in seeds):
                seeds.append((score, variant, rect))
            if len(seeds) == 5:
                break
        results[key] = seeds
    return results


def refine(query, candidate, bounds, variant=0, coarse_first=False):
    candidate = orientation(candidate, variant)
    # Bigger source grid allows subpixel fitting without changing the scoring grids.
    data = tone(raster(candidate, (400, 336)))
    template = tone(raster(query, (120, 88)))
    y, x = np.indices(template.shape, dtype=float)
    y, x = (y + 0.5) / y.shape[0], (x + 0.5) / x.shape[1]
    train, test = train_mask(template.shape)
    high_template = banded(template)

    def sample(params):
        left, top, right, bottom = params
        col = (left + x * (right - left)) * data.shape[1] - 0.5
        row = (top + y * (bottom - top)) * data.shape[0] - 0.5
        return map_coordinates(data, [row, col], order=1, mode="nearest")

    def loss(params):
        return -ncc(high_template, banded(sample(params)), train)

    def fit(function, start, limit):
        return minimize(
            function, start, method="Powell",
            bounds=[(v - limit, v + limit) for v in start],
            options={"xtol": 0.0005, "ftol": 0.002, "maxiter": 16},
        )

    if coarse_first:
        soft_template = coarse_band(template)
        def soft_loss(params):
            return -ncc(soft_template, coarse_band(sample(params)), train)

        bounds = fit(soft_loss, bounds, 0.055).x
    opt = fit(loss, bounds, 0.02 if coarse_first else 0.047)
    params = opt.x if opt.fun < loss(bounds) else bounds
    sampled = sample(params)
    high = banded(sampled)
    quadrants = []
    for rows in (y < 0.5, y >= 0.5):
        for cols in (x < 0.5, x >= 0.5):
            quadrants.append(round(ncc(high_template, high, test & rows & cols), 5))
    return {
        "orientation": ORIENTATIONS[variant],
        "normalized_crop_xyxy": [round(float(v), 5) for v in params],
        "highpass_fit": round(ncc(high_template, high, train), 5),
        "highpass_test": round(ncc(high_template, high, test), 5),
        "tone_test": round(ncc(template, sampled, test), 5),
        "highpass_test_quadrants": quadrants,
    }


def main():
    images, source_hashes = {}, {}
    for label, (video, seconds, box) in VIDEO.items():
        path = BASE / video / f"{seconds:06}.jpg"
        source_hashes[label] = sha(path)
        images[label] = Image.open(path).convert("RGB").crop(box)
    pdf = HERE / "published.pdf"
    source_hashes["published_pdf"] = sha(pdf)
    with fitz.open(pdf) as doc:
        for figure, xref in FIGURES.items():
            pixmap = fitz.Pixmap(doc, xref)
            key = f"figure_{figure:02}"
            images[key] = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
            source_hashes[key] = hashlib.sha256(pixmap.samples).hexdigest()
    for i in (2, 3):
        path = HERE / f"site-{i}.png"
        images[f"site_{i}"] = Image.open(path).convert("RGB")
        source_hashes[f"site_{i}"] = sha(path)

    sources = {key: im for key, im in images.items() if key.startswith(("figure_", "site_"))}
    targets = ("january_upper", "january_lower", "january_other", "january_later")
    results = {}
    for target in targets:
        found = shortlist(images[target], sources)
        matches = {}
        for key, options in found.items():
            # Keep the best fit on training pixels. The test pixels never select it.
            fits = [refine(images[target], sources[key], box, variant, coarse_first=True)
                    for _, variant, box in options]
            matches[key] = max(fits, key=lambda fit: fit["highpass_fit"])
        results[target] = matches
        top = sorted(matches.items(), key=lambda kv: kv[1]["highpass_fit"], reverse=True)[:3]
        print(target, [(key, row["highpass_fit"], row["highpass_test"]) for key, row in top], flush=True)

    controls = {}
    whole = (0, 0, 1, 1)
    for left, right in (
        ("january_upper", "spoleto_upper"),
        ("january_lower", "spoleto_lower"),
        ("january_other", "spoleto_other"),
        ("january_upper", "spoleto_lower"),
        ("january_other", "spoleto_upper"),
        ("january_upper", "site_2"),
        ("site_2", "site_3"),
    ):
        controls[f"{left}__{right}"] = refine(images[left], images[right], whole)
    first, second = (images[key] for key in ("figure_21", "figure_22"))
    # The plots are individually trimmed to remove chart axes, labels and color bars.
    cropped = []
    for im in (first, second):
        left, top, right, bottom = (0.075, 0.07, 0.89, 0.89)
        cropped.append(im.crop((round(im.width * left), round(im.height * top),
                                round(im.width * right), round(im.height * bottom))))
    controls["figure_21__figure_22_plot_interior"] = refine(*cropped, whole)

    site_a, site_b = images["site_2"], images["site_3"]
    controls["site_2__site_3_top_halves"] = refine(
        site_a.crop((0, 0, 1431, 380)), site_b.crop((0, 0, 1429, 380)), whole,
    )
    transformed = site_a.crop((214, 50, 1238, 390)).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    transformed = transformed.resize((445, 270), Image.Resampling.BICUBIC)
    options = shortlist(transformed, {"site_3": site_b})["site_3"]
    transformed_fits = [
        refine(transformed, site_b, box, variant, coarse_first=True)
        for _, variant, box in options
    ]
    controls["site_2_crop_flip_stretch__site_3"] = max(
        transformed_fits, key=lambda fit: fit["highpass_fit"],
    )

    output = {
        "video_crops": VIDEO,
        "pdf_xrefs": FIGURES,
        "sha256": source_hashes,
        "controls": controls,
        "matches": results,
    }
    (HERE / "scores.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
