"""Separate, bounded distributional checks for divergent deterministic trajectories.

This module cannot select an export. Thresholds are engineering margins, not
estimated from the candidate or relaxed to accommodate a failed reference.
"""
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np

from cases import read, write
from evaluate import compare, measurements


LIMITS = dict(spectrum_tv=.25, wasserstein_sigma=.25, portrait_tv=.30,
              mean_sigma=.40, std_sigma=.25, covariance=.25, lagged_covariance=.25, window_w1=.80)
DRAWS = 500
SEED = 7919
MESSAGES = {
    "similar": "Статистика в допуске. Поточечная точность не подтверждена.",
    "different": "Есть статистические расхождения.",
    "inconclusive": "Недостаточно данных для подтверждения сходства.",
    "not_applicable": "Нет оснований для статистического сравнения.",
}


def verdict(status, reason, **data):
    return dict(status=status, message=MESSAGES[status], reason=reason,
                limits=LIMITS, strict=False, **data)


def correlation_length(ref):
    """First 1/e autocorrelation crossing. Preserve at least two such lengths per block."""
    n = len(ref)
    length = 8
    for channel in ref.T:
        z = channel - channel.mean()
        size = 1 << (2*n - 1).bit_length()
        ac = np.fft.irfft(abs(np.fft.rfft(z, size)) ** 2, size)[:n//2]
        ix = np.flatnonzero(ac < ac[0] / math.e)
        if not len(ix):
            return n
        length = max(length, 2 * int(ix[0]))
    return length


def bounds(x, ref, block):
    """Independent non-overlapping block bootstrap. Preserve all channels together.

    Re-centre each bootstrap difference about its observed value. The maximum
    across channels and the two normalised moments gives a joint uncertainty
    allowance, expressed in units of the equivalence margins.
    """
    count = min(len(ref) // block, 256)
    if count < 12:
        return None
    size = len(ref) // count
    rng = np.random.default_rng(SEED)

    def estimate(a):
        means, squares = a.mean(axis=0), np.mean(a*a, axis=0)
        grouped = a[:size*count].reshape(count, size, -1)
        draws = rng.multinomial(count, np.full(count, 1/count), DRAWS) / count
        m = draws @ grouped.mean(axis=1)
        sq = draws @ np.mean(grouped * grouped, axis=1)
        point = np.stack((means, np.sqrt(np.maximum(0., squares - means**2))))
        sample = np.stack((m, np.sqrt(np.maximum(0., sq - m*m))), axis=1)
        return point, sample

    local, a = estimate(x)
    baseline, b = estimate(ref)
    scales = np.array([LIMITS["mean_sigma"], LIMITS["std_sigma"]])[:, None]
    difference = local - baseline
    radius = np.max(abs(a - b - difference) / scales, axis=(1, 2))
    q = float(np.quantile(radius, .95))
    upper = np.max(abs(difference) + q * scales, axis=1)
    return dict(block_samples=int(size), blocks=int(count), draws=DRAWS, seed=SEED,
                mean_upper=float(upper[0]), std_upper=float(upper[1]),
                within=bool(upper[0] <= scales[0, 0] and upper[1] <= scales[1, 0]))


def distances(x, ref, axes, lag):
    from dynamics import spectrum

    # Both matrices have already been centred and scaled using the fine reference.
    w1 = abs(np.sort(x, axis=0) - np.sort(ref, axis=0)).mean(axis=0)
    spectrum_tv = [float(abs(spectrum(a) - spectrum(b)).sum() / 2) for a, b in zip(x.T, ref.T)]
    windows = []
    for a, b in zip(np.array_split(x, 4), np.array_split(ref, 4)):
        windows.append(float(abs(np.sort(a, axis=0) - np.sort(b, axis=0)).mean(axis=0).max()))
    def lagged(u):
        z = u - u.mean(axis=0)
        return (z[:-lag].T @ z[lag:]) / (len(z) - lag)

    values = dict(spectrum_tv=max(spectrum_tv), wasserstein_sigma=float(w1.max()),
                  mean_sigma=float(abs(x.mean(axis=0) - ref.mean(axis=0)).max()),
                  std_sigma=float(abs(x.std(axis=0) - ref.std(axis=0)).max()),
                  covariance=float(abs(np.cov(x.T) - np.cov(ref.T)).max()), window_w1=max(windows),
                  lagged_covariance=float(abs(lagged(x) - lagged(ref)).max()))
    # Common bins for every projection. Keep overflow in edge bins.
    def indices(a):
        return np.clip(np.floor((a+5)*2.4), 0, 23).astype(np.int32)
    aa, bb = indices(x), indices(ref)
    portraits = []
    for i, name in enumerate(axes):
        for j in range(i):
            def density(u):
                return np.bincount(u[:, j]*24 + u[:, i], minlength=576) / len(u)
            tv = float(abs(density(aa) - density(bb)).sum() / 2)
            portraits.append(dict(nodes=[axes[j], name], tv=tv))
    values["portrait_tv"] = max(p["tv"] for p in portraits)
    return dict(metrics=values, failed=[k for k, v in values.items() if v > LIMITS[k]],
                windows=windows, portraits=portraits, channels=[
                    dict(node=n, wasserstein_sigma=float(w), spectrum_tv=s)
                    for n, w, s in zip(axes, w1, spectrum_tv)])


def assess(local, regular, fine, names, early):
    """Compare the held-out 95% against fine ngspice, including the reference cross-check."""
    if (fine.ndim != 2 or local.shape != fine.shape or regular.shape != fine.shape
            or len(names) != fine.shape[1] or len(fine) < 4096 or not 2 <= len(names) <= 16
            or not all(np.isfinite(v).all() for v in (local, regular, fine))):
        return verdict("not_applicable", "Нужны полные равномерные ряды от 4096 точек и 2–16 выходов.")
    first = math.ceil(len(fine) * .05)
    x, ref, ng = local[first:], fine[first:], regular[first:]
    sigma = ref.std(axis=0)
    varying = sigma > 1e-8
    constant = ~varying
    if varying.sum() < 2:
        return verdict("not_applicable", "Меньше двух переменных выходов.")
    if constant.any() and any(np.max(abs(a[:, constant]-ref[:, constant])) > 2e-5 for a in (x, ng)):
        return verdict("different", "Изменился постоянный выход.")
    center = ref.mean(axis=0)[varying]
    axes = [n for n, keep in zip(names, varying) if keep]
    x, ref, ng = ((u[:, varying] - center) / sigma[varying] for u in (x, ref, ng))
    data = dict(start_index=first, samples=len(ref), early=early, axes=axes)
    if float(np.sqrt(np.mean((ng-ref)**2, axis=0)).max()) < .10:
        return verdict("not_applicable", "Опорные траектории не расходятся существенно.", **data)
    block = correlation_length(ref)
    # A time-reversed orbit can have identical spectra and histograms.
    # Direction-sensitive cross terms are measured at a reference-only lag.
    lag = max(1, block // 4)
    model = distances(x, ref, axes, lag)
    baseline = distances(ng, ref, axes, lag)
    ci = bounds(x, ref, block)
    data.update(local=model, baseline=baseline, uncertainty=ci, minimum_block=block, lag=lag)
    if not early["ok"]:
        return verdict("inconclusive", "Начальный участок не подтверждён.", **data)
    if baseline["failed"]:
        return verdict("inconclusive", "Расходятся расчёты ngspice по метрикам " + ", ".join(baseline["failed"]), **data)
    if ci is None:
        return verdict("inconclusive", "Меньше 12 блоков с учётом автокорреляции.", **data)
    if model["failed"]:
        return verdict("different", "За пределами допуска " + ", ".join(model["failed"]), **data)
    if not ci["within"]:
        return verdict("inconclusive", "Верхняя граница неопределённости вышла за допуск.", **data)
    return verdict("similar", "Начало и проверяемые статистические свойства в допуске.", **data)


def initial_check(d, c, tag, error, base_error, cancel):
    """If the two ngspice runs disagree even at the start, repeat *full*
    transients with smaller TMAX. Use only their prefix for this secondary
    diagnostic, preserving the original strict verdict and all original files.
    """
    short = all(e["short"] for e in [error, *error.get("uniform", [])])
    row = dict(ok=bool(short), original=bool(short), trials=[])
    if (short or base_error["short"] or tag != "native" or c["start"] or
            c["count"] * 60 > 10_000_000 or len(c["nodes"]) > 4):
        return row
    from spice import refine_tran
    from jobs import reference

    limit = c["stop"] / 20
    # Retain exact TSTEP, start, stop and initial condition semantics.
    net = (d / "input.cir").read_text(encoding="utf8")
    previous = None
    for multiplier in (8, 12):
        if cancel():
            raise InterruptedError("Stopped")
        with tempfile.TemporaryDirectory(dir=d) as folder:
            tmp = Path(folder)
            shutil.copyfile(d / "case.json", tmp / "case.json")
            (tmp / "input.cir").write_text(refine_tran(net, multiplier), encoding="utf8")
            reference(tmp, "fine", timeout=180)
            with np.load(tmp / "fine.npz", allow_pickle=False) as raw:
                times = raw["raw_t"]
                n = np.searchsorted(times, limit, side="right") + 1
                times = times[:n].copy()
                values = raw["raw_y"][:n].copy()
            if times[0] > c["h"] or times[-1] < limit:
                raise ValueError("Incomplete prefix")
            knots = np.arange(1, int(limit / c["h"])+1) * c["h"]
            grid = np.unique(np.r_[times[:-1], knots[knots <= limit], limit])
            target = np.column_stack([np.interp(grid, times, v) for v in values.T])
            model, _ = measurements(d, c, tag, grid, interpolate=True)

            def check(a, b, t):
                m = compare(a, b, c["nodes"], t)
                return dict(ok=all(ch["rmse_V"] <= 2e-5 + .001*ch["ref_peak_V"] for ch in m["channels"]),
                            rmse_V=m["worst_V"])

            trial = dict(max_step_divisor=5*multiplier, end_s=read(tmp / "fine.json")["last"],
                         samples=len(grid), **check(model, target, grid))
            row["trials"].append(trial)
            if previous is not None:
                t0, y0 = previous
                overlap = grid >= t0[0]
                control = np.column_stack([np.interp(grid[overlap], t0, v) for v in y0.T])
                row["agreement"] = check(control, target[overlap], grid[overlap])
                row["ok"] = row["agreement"]["ok"] and all(r["ok"] for r in row["trials"])
            previous = (grid, target)
    return row
