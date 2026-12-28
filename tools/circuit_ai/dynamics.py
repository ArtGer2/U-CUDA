"""Descriptive diagnostics for divergent transients. Never used to authorise an export."""
import math

import numpy as np

from cases import read, write
from evaluate import measurements, reference_arrays


def spectrum(x):
    # Overlapped Hann segments reduce the variance of a single periodogram.
    width = min(1024, 2 ** int(math.log2(len(x) // 4)))
    chunks = np.lib.stride_tricks.sliding_window_view(x, width)[::width // 2]
    centered = chunks - chunks.mean(axis=1, keepdims=True)
    power = np.mean(abs(np.fft.rfft(centered * np.hanning(width))) ** 2, axis=0)
    return power / max(power.sum(), 1e-30)


def divergence(points, h):
    """Finite-window slope of log neighbour distances (1/s), not proof of chaos."""
    n = len(points)
    horizon = min(48, n // 20)
    if n < 512:
        return None
    ids = np.arange(n - horizon)
    # Use a fixed set of anchors, excluding temporal neighbours and duplicates.
    anchors = np.linspace(0, len(ids)-1, min(160, len(ids)), dtype=int)
    distances = []
    steps = np.arange(horizon)
    for i in anchors:
        sq = np.sum((points[ids] - points[i]) ** 2, axis=1)
        sq[(abs(ids-i) < 2 * horizon) | (sq < 1e-18)] = np.inf
        j = int(sq.argmin())
        if sq[j] < .25:
            delta = points[i + steps] - points[j + steps]
            distances.append(np.log(np.maximum(1e-12, np.linalg.norm(delta, axis=1))))
    if len(distances) < 32:
        return None
    y = np.mean(distances, axis=0)
    slope = float(np.polyfit(steps * h, y, 1)[0])
    return {"slope_per_s": slope, "pairs": len(distances), "window_s": float(h * (horizon - 1))}


def metrics(x, ref, nodes, h, short):
    if x.shape != ref.shape or len(x) < 512 or h <= 0 or x.shape[1] != len(nodes):
        raise ValueError("Insufficient trajectory")
    if not (np.isfinite(x).all() and np.isfinite(ref).all()):
        raise ValueError("Nonfinite trajectory")
    # Keep the original sampling rate for the spectrum. Subsample only the
    # phase portrait and neighbour search, with the same stride for both runs.
    sigma = ref.std(axis=0)
    axes = np.flatnonzero(sigma > 1e-8)
    if not len(axes):
        raise ValueError("No varying reference channels")
    channels = []
    for i in axes:
        a, b = x[:, i], ref[:, i]
        spectral = abs(spectrum(a) - spectrum(b)).sum() / 2
        w1 = abs(np.sort(a) - np.sort(b)).mean() / sigma[i]
        channels.append(dict(node=nodes[i], spectrum_tv=float(spectral), wasserstein_sigma=float(w1)))
    stride = max(1, math.ceil(len(x) / 4096))
    idx = axes[:2]
    center = ref[:, idx].mean(axis=0)

    def portrait(a):
        u = (a[::stride, idx] - center) / sigma[idx]
        if len(idx) == 1:
            v = u[:, 0]
            u = np.column_stack((v[:-8], v[8:]))
        return u

    a, b = portrait(x), portrait(ref)
    def density(u):
        # Shared bins, including out-of-range values at the edges.
        return np.histogram2d(*np.clip(u.T, -5, 5), bins=24, range=[[-5, 5]]*2)[0] / len(u)

    tv = float(abs(density(a) - density(b)).sum() / 2)
    spec = max(r["spectrum_tv"] for r in channels)
    dist = max(r["wasserstein_sigma"] for r in channels)
    return dict(short=bool(short), channels=channels, spectrum_tv=spec, wasserstein_sigma=dist,
                portrait_tv=tv, axes=[nodes[i] for i in idx], stride=stride, lag=8 if len(idx) == 1 else 0,
                divergence=divergence(a, stride * h), reference_divergence=divergence(b, stride * h),
                similar=bool(short and dist <= .25 and spec <= .25 and tv <= .30))


def diagnose(d, c, result, cancel=lambda: False):
    b = read(d / "base.json")
    native = b.get("native", {})
    if not c["h"] or not b["fine"] or c["count"] < 512 or len(c["nodes"]) > 16:
        return
    t, ng, ref, _ = reference_arrays(d)
    if len(t) < 512 or not np.allclose(np.diff(t), c["h"], rtol=1e-8, atol=c["h"] * 1e-8):
        return
    if native and not native.get("delegated"):
        values, _ = measurements(d, c, "native", t)
        error, tag = native["error"], "native"
    elif result.get("error"):
        from arithmetic import Model

        m = Model(read(d / f"answer-{result['attempt']}.json")["answer"], c, None)
        values, _ = measurements(d, c, "candidate", t, m)
        error, tag = result["error"], "candidate"
    else:
        return
    with np.errstate(over="raise", invalid="raise"):
        short = all(e["short"] for e in [error, *error.get("uniform", [])])
        local = metrics(values, ref, c["nodes"], c["h"], short)
        baseline = metrics(ng, ref, c["nodes"], c["h"], b["ng"]["error"]["short"])
    write(d / "dynamics.json", dict(source=tag, local=local, ng=baseline, samples=len(t), diagnostic_only=True))
    from statistical_check import assess, initial_check

    if not c.get("verify_native") or c["negative"] or c["noise"] or not error.get("coverage"):
        return
    if error["coverage"]["stop"] != c["stop"] or error["coverage"]["start"] > c["start"] + c["h"]:
        return
    ng_error = b["ng"]["error"]
    early = {"ok": bool(short), "original": bool(short), "trials": []}
    # Do not spend extra reference runs on isolated switch timing errors.
    stats = assess(values, ng, ref, c["nodes"], early)
    if (stats["status"] == "inconclusive" and not short and not ng_error["short"]
            and not stats["baseline"]["failed"]):
        try:
            early = initial_check(d, c, tag, error, ng_error, cancel)
            stats = assess(values, ng, ref, c["nodes"], early)
        except InterruptedError:
            raise
        except (ValueError, RuntimeError, ArithmeticError, OSError) as exc:
            stats["early_failure"] = str(exc)[:240]
    stats.update(source=tag, step_s=c["h"], stop_s=c["stop"], diagnostic_only=True)
    write(d / "statistics.json", stats)
    return stats
