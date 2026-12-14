"""Check the lead-in difference and relative transfer rate in two audio excerpts.
Prior test https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7688332742. This is an exploratory correction for the known lead-in mismatch.
Inputs and limitations as in strikes.py. Use the same two permitted excerpts.
"""
from strikes import *
from scipy.optimize import minimize_scalar


def onset(x):
    n = FS // 10
    # the second transfer starts during the first window. Only use the available sound, with zero energy before the clip.
    a = np.r_[np.zeros(n), x[:FS] ** 2]
    k = np.r_[0.0, np.cumsum(a)]
    return float(np.argmax(k[2 * n :] - 2 * k[n:-n] + k[: -2 * n]) / FS)


def run(first, second, prev):
    q = json.loads(prev.read_bytes())
    assert (
        digest(first) == q["primary"]["local_excerpt_sha256"]
        and digest(second) == q["second"]["local_excerpt_sha256"]
    )
    x = decode(first)
    y = decode(second)
    ta = np.array([r["s"] for r in q["primary"]["picks"]])
    u = [r["s"] for r in q["second"]["picks"]]
    tb = np.array([onset(y[:, 2]), *u[:2]])
    speed = float((tb[2] - tb[1]) / (ta[2] - ta[1]))
    intercept = float(tb[1] - ta[1] * speed)
    predicted = float(intercept + speed * ta[0])

    def match(a, b, t, v, duration, gamma):
        tx = segment(a, t, duration)
        pos = v * FS + gamma * np.arange(len(tx))
        assert pos[0] >= 0 and pos[-1] <= len(b) - 1
        y = np.interp(pos, np.arange(len(b)), b)
        return float(np.sum(tx * y) / np.sqrt(np.sum(tx * tx) * np.sum(y * y)))

    tests = {}
    for k, low, high in [("low", 20, 500), ("high", 500, 1600), ("all", 20, 1600)]:
        f = butter(5, [low, high], fs=FS, output="sos", btype="bandpass")
        a = sosfiltfilt(f, x[:, 2])
        b = sosfiltfilt(f, y[:, 2])

        # Train the time warp on the last two impact times alone. Then try one precision refinement on hit 2 alone and hold that transform still on hits 1 and 3.
        def test(gamma, shift):
            z = []
            for t in ta:
                z.append(match(a, b, t, shift + t * gamma, 2.0, gamma))
            return z

        if k == "low":

            def best(gamma):
                v = tb[1] - ta[1] * gamma
                choose = minimize_scalar(
                    lambda h: -abs(match(a, b, ta[1], tb[1] + h, 2.0, gamma)),
                    bounds=(-0.002, 0.002),
                    method="bounded",
                    options={"xatol": 1.0e-8},
                )
                return choose.fun, v + choose.x

            fit = minimize_scalar(
                lambda g: best(g)[0],
                method="bounded",
                bounds=(speed - 0.001, speed + 0.001),
                options={"xatol": 1.0e-8},
            )
            refine = float(fit.x)
            move = float(best(refine)[1])
        samples = [float(match(a, b, t, v, 2.0, 1.0)) for t, v in zip(ta, tb)]
        tests[k] = dict(
            no_rate_correction=samples,
            two_time_only=test(speed, intercept),
            fitted_to_second=test(refine, move),
        )
    revised = {
        k: [spectrum(y[:, j], t + 0.1) for t in tb] for j, k in enumerate(["left", "right", "mix"])
    }
    print("timing", ta, tb, speed, intercept, predicted, refine, move)
    print(tests)
    print("peaks", [[round(t[0], 2) for t in a["peaks"][:6]] for a in revised["mix"]])
    return dict(
        prior=digest(prev),
        primary=ta.tolist(),
        second=tb.tolist(),
        slope_from_last_two_onsets=speed,
        intercept=intercept,
        first_predicted_by_other_two=predicted,
        refine_on_second_only=[refine, move],
        correlations=tests,
        revised_windows=revised,
        limits="The first hit in the full album transfer has no long lead. The two decays in the original 3-9 s and 9-15 s windows correspond to events two and three. The third window of that procedure contains a different sustained event. Keep both reads. No external clock fixes the absolute pitch.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["first", "second", "results", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    r = run(a.first, a.second, a.results)
    if a.verify:
        assert r == json.loads(a.out.read_bytes())
    else:
        a.out.write_text(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
