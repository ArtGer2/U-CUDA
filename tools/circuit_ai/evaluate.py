import json
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from arithmetic import Model
from cases import number, read, write
from jobs import command, retry_radau
from providers import SOL, generate


def reference_arrays(d):
    fine = (d / "fine.npz").is_file() and (d / "fine.json").is_file()

    def trace(file):
        with np.load(d / file, allow_pickle=False) as dat:
            return dat["t"], dat["y"]

    t, y = trace("ng.npz")
    if fine:
        tf, ref = trace("fine.npz")
        if t.shape != tf.shape or not np.allclose(t, tf, atol=1.0e-19, rtol=1.0e-10):
            raise ValueError("grids differ")
    else:
        ref = y
    return t, y, ref, fine


def compare(y, r, nodes, times=None):
    if y.shape != r.shape or y.ndim != 2 or len(y) == 0 or y.shape[1] != len(nodes):
        raise ValueError("incomplete channels")
    if not (np.isfinite(y).all() and np.isfinite(r).all()):
        raise ValueError("nonfinite")
    e = np.abs(y - r)
    levels = np.abs(r)
    p = max(1, len(e) // 20)

    if times is not None:
        # Adaptive points cluster around edges. Integrate over time, including the
        # exact first-5% boundary, instead of giving each solver point equal weight.
        boundary = times[0] + (times[-1] - times[0]) / 20
        p = np.searchsorted(times, boundary, side="right")

    def rms(a):
        if times is None:
            return np.sqrt(np.mean(a * a, axis=0))
        span = times[: len(a)]
        widths = np.diff(span)
        weights = np.r_[widths, 0] + np.r_[0, widths]
        return np.sqrt(weights @ (a * a) / (2 * (span[-1] - span[0])))

    with np.errstate(over="raise", invalid="raise"):
        full = rms(e)
        initial = rms(e[:p])
        power = rms(levels)
        peak = e.max(axis=0)
        scale = np.maximum(1e-8, levels.max(axis=0))
        limit = 2e-5 + 0.001 * scale
        long_limit = 1.0e-4 + 0.01 * scale
        short_pass = bool((initial <= limit).all())
        full_pass = bool((full <= long_limit).all() and (peak <= (0.001 + 0.05 * scale)).all())
        rows = [
            {
                "node": n,
                "rmse_V": float(full[i]),
                "first5_V": float(initial[i]),
                "max_V": float(peak[i]),
                "ref_peak_V": float(scale[i]),
                "rms_delta_V": float(abs(rms(abs(y[:, i])) - power[i])),
                "relative_pct": float(100 * full[i] / power[i]) if power[i] > 1e-12 else None,
            }
            for i, n in enumerate(nodes)
        ]
    return {
        "samples": len(e),
        "channels": rows,
        "short": short_pass,
        "full": full_pass,
        "worst_V": float(full.max()),
        "max_V": float(peak.max()),
        "first5_V": float(initial.max()),
    }


def ac_response(d, c, meta, t):
    # Complex small-signal U-CUDA linearization about the computed operating point.
    text = (d / "input.cir").read_text(encoding="utf8")
    sources = re.findall(r"(?im)^(V\S+)\s+\S+\s+\S+.*?\sAC\s+(\S+)(?:[ \t]+([^\s]+))?[ \t]*$", text)
    if not sources:
        raise ValueError("No AC voltage excitation")
    n = len(meta["vars"])
    J = np.fromfile(d / "jacobian.bin", dtype="<f8").reshape(n, n)
    rhs = np.zeros(n, dtype=complex)
    M = np.diag(np.arange(n) < meta["nx"])
    for name, value, phase in sources:
        name = name.lower()
        idx = [
            k
            for k, expr in enumerate(meta["rhs"])
            if re.search(r"\b" + re.escape(name) + r"(_vo)?\b", expr)
        ]
        if len(idx) != 1:
            raise ValueError("AC source not uniquely mapped")
        rhs[idx[0]] = number(value) * np.exp(1j * np.deg2rad(float(phase or 0)))
    return np.stack([np.linalg.solve(J - 2j * np.pi * f * M, rhs) for f in t])


def interpolate_steps(raw, initial, h, t, model, columns):
    """Interpolate solved states only inside the trajectory. Evaluate explicit t expressions at t."""
    if len(initial) != raw.shape[1] or t[0] < 0 or t[-1] > len(raw) * h * (1 + 1e-13):
        raise ValueError("Solver trajectory does not cover the requested interval through TSTOP")
    result = np.empty((len(t), len(columns) if model is None else len(model.outputs)))
    initial = np.asarray(initial)
    for start in range(0, len(t), 16384):
        part = slice(start, start + 16384)
        point = t[part] / h
        right = np.clip(np.ceil(point).astype(int), 1, len(raw))
        left = right - 1
        x = raw[np.maximum(left - 1, 0)]
        x[left == 0] = initial
        x += (raw[right - 1] - x) * (point - left).clip(0, 1)[:, None]
        result[part] = model.observe(t[part], x, False) if model is not None else x[:, columns]
    return result


def measurements(d, c, tag, t, model=None, *, interpolate=False):
    if model is not None and (not model.size or model.assignments or not c["h"]):
        meta = {
            "vars": ["q" + str(i) for i in range(model.size)],
            "engine": "expression" if c["h"] else "AC residuals (NumPy)",
            "solve_s": 0,
            "total_s": 0,
        }
        raw = None
        wall = 0
    else:
        timing = read(d / (tag + ".time.json"))
        if timing["exit"]:
            raise ValueError((d / (tag + ".log")).read_text(encoding="utf8", errors="replace")[-320:])
        wall = timing["seconds"]
        meta = read(d / (tag + ".json"))
        if c["h"]:
            n = len(meta["vars"])
            f = d / (tag + ".bin")
            steps = meta.get("substeps", 1)
            if steps not in (1, 2, 4, 8) or f.stat().st_size != c["count"] * steps * n * 8:
                raise ValueError("unexpected byte count")
            raw = np.memmap(f, mode="r", dtype="<f8", shape=(c["count"] * steps, n))
            if interpolate:
                if model is not None and meta["vars"] != ["q" + str(i) for i in range(model.size)]:
                    raise ValueError("state order mismatch")
                columns = []
                if model is None:
                    match = {k.lower(): v for k, v in meta["nodes"]}
                    columns = [meta["vars"].index(match[n]) for n in c["nodes"]]
                return interpolate_steps(raw, meta["initial"], c["h"] / steps, t, model, columns), meta
            raw = raw[steps - 1 :: steps]
            ix = np.rint(t / c["h"]).astype(int) - 1
            if (
                (ix < 0).any()
                or (ix >= len(raw)).any()
                or not np.allclose(t, (ix + 1) * c["h"], rtol=1e-10, atol=1e-19)
            ):
                raise ValueError("time grid mismatch")
            if ix[0] or len(t) != len(raw) or np.any(np.diff(ix) != 1):
                raw = raw[ix]
    start = time.perf_counter()
    if model is not None:
        if model.size and meta["vars"] != ["q" + str(i) for i in range(model.size)]:
            raise ValueError("state order mismatch")
        y = (
            model.direct(t)
            if model.assignments
            else model.observe(t, raw, False)
            if c["h"]
            else model.ac(t)
        )
    else:
        if not c["h"]:
            raw = ac_response(d, c, meta, t)
        match = {k.lower(): v for k, v in meta["nodes"]}
        y = raw[:, [meta["vars"].index(match[n]) for n in c["nodes"]]]
    dt = time.perf_counter() - start
    return y, {
        "engine": meta["engine"],
        "variables": len(meta["vars"]),
        "solve_s": meta.get("solve_s", meta["total_s"]) + dt,
        "wall_s": wall + dt,
        "compile_s": meta.get("compile_s", 0),
        "delegated": meta.get("delegated", False),
    }


def raw_trace(d, tag, c):
    with np.load(d / (tag + ".npz"), allow_pickle=False) as dat:
        if "raw_t" not in dat or "raw_y" not in dat:
            raise ValueError("Missing adaptive ngspice samples. Recompute the reference.")
        times, volts = dat["raw_t"], dat["raw_y"]
    if (
        times.ndim != 1
        or len(times) < 2
        or len(times) != read(d / (tag + ".json"))["raw"]
        or volts.shape != (len(times), len(c["nodes"]))
        or not np.isfinite(times).all()
        or not np.isfinite(volts).all()
        or np.any(np.diff(times) < 0)
        or times[0] > c["start"] + c["h"]
        or times[-1] < c["stop"] * (1 - 1e-13)
    ):
        raise ValueError("Incomplete adaptive ngspice trace")
    return times, volts


def validation_grid(d, c, steps):
    """Keep every reference event and solver substep, including both ends of the observed interval."""
    times, volts = raw_trace(d, "fine", c)
    start = max(c["start"], times[0])
    stop = c["stop"]
    if start >= stop or steps not in (1, 2, 4, 8):
        raise ValueError("Empty validation interval or invalid step count")
    ticks = np.arange(1, c["count"] * steps + 1) * (c["h"] / steps)
    ticks = ticks[(ticks >= start) & (ticks <= stop)]
    keep = (times >= start) & (times <= stop)
    grid = np.unique(np.r_[times[keep], ticks, start, start + (stop - start) / 20, stop])
    # Keep both sides of simultaneous transitions. np.interp alone would select only the last.
    repeated = np.any(np.diff(times) == 0)
    if repeated:
        index = np.searchsorted(grid, times[keep])
        counts = np.bincount(index, minlength=len(grid))
        grid = np.repeat(grid, np.maximum(1, counts))
    ref = np.stack([np.interp(grid, times, v) for v in volts.T], axis=1)
    if repeated:
        ref[np.repeat(counts > 0, np.maximum(1, counts))] = volts[keep]
    return grid, ref


def validation_error(d, c, tag, x, ref, fine, model=None, steps=1):
    sampled = compare(x, ref, c["nodes"])
    if not c["h"] or not fine:
        return sampled
    grid, target = validation_grid(d, c, steps)
    values, _ = measurements(d, c, tag, grid, model, interpolate=True)
    metric = compare(values, target, c["nodes"], grid)
    checks = [sampled]
    if steps > 1:
        ticks = np.arange(1, c["count"] * steps + 1) * (c["h"] / steps)
        ix = np.searchsorted(grid, ticks[(ticks >= grid[0]) & (ticks <= grid[-1])], side="right") - 1
        checks.append(compare(values[ix], target[ix], c["nodes"]))
    metric.update(
        coverage={"start": float(grid[0]), "stop": float(grid[-1]), "substeps": steps},
        uniform=checks,
    )
    return metric


def has_coverage(c, metric):
    """Old transient reports contain only decimated samples. They cannot certify an export."""
    return not c.get("h") or metric.get("coverage", {}).get("stop") == c["stop"]


def normal_trace(d, c, grid):
    times, volts = raw_trace(d, "ng", c)
    return np.stack([np.interp(grid, times, v) for v in volts.T], axis=1)


def benchmark_native(d):
    c = read(d / "case.json")
    t, y, ref, fine = reference_arrays(d)
    row = {"fine": fine, "ng": read(d / "ng.json"), "ng_wall": read(d / "ng.time.json")["seconds"]}
    if fine:
        if c["h"]:
            grid, target = validation_grid(d, c, 1)
            normal = normal_trace(d, c, grid)
            row["ng"]["error"] = compare(normal, target, c["nodes"], grid)
            del grid, target, normal
        else:
            row["ng"]["error"] = compare(y, ref, c["nodes"])
    if c.get("verify_native") and not (d / "native.time.json").exists():
        write(d / "base.json", row)
        return row
    try:
        x, meta = measurements(d, c, "native", t)
        steps = c.get("native_substeps", 1)
        error = validation_error(d, c, "native", x, ref, fine and not meta["delegated"], steps=steps)
        row["native"] = dict(meta, error=error, substeps=steps, vs_ng=compare(x, y, c["nodes"]))
    except Exception as e:  # noqa: BLE001 - record failure and continue the independent run
        row["native_error"] = str(e)[:350]
    write(d / "base.json", row)
    return row


def trial(d, engine, a, tag="candidate", substeps=1):
    c = read(d / "case.json")
    t, y, ref, fine = reference_arrays(d)
    start = time.perf_counter()
    model = Model(a, dict(c, substeps=substeps), d)
    pre = time.perf_counter() - start
    if model.size and c["h"] and not model.assignments:
        command(d, tag, [engine, tag])
    x, meta = measurements(d, c, tag, t, model)
    meta["wall_s"] += pre
    meta["substeps"] = substeps
    metric = validation_error(d, c, tag, x, ref, fine, model, substeps)
    vs_ng = compare(x, y, c["nodes"])
    checks = [metric, *metric.get("uniform", [])]
    short = all(m["short"] for m in checks)
    status = "verified" if accepted(metric) else "drift" if short else "rejected"
    if any(row["rms_delta_V"] > 0.01 + 0.1 * row["ref_peak_V"] for m in checks for row in m["channels"]):
        status = "rejected"
    if c["noise"]:
        status = "stochastic"
    if c["negative"]:
        status = "invalid input"
    if not fine and status == "verified":
        status = "single reference"
    result = dict(meta, short=short, status=status, error=metric, vs_ng=vs_ng)
    if (d / "native.json").exists() and (d / "native.time.json").exists():
        try:
            u, _ = measurements(d, c, "native", t)
            result["vs_native"] = compare(x, u, c["nodes"])
        except Exception as e:  # noqa: BLE001 - record failure and continue the independent run
            result["comparison_error"] = str(e)[:300]
    return result


def accepted(metric):
    return (
        metric["short"]
        and metric["full"]
        and all(accepted(m) for m in metric.get("uniform", []))
        and all(ch["rms_delta_V"] <= 0.01 + 0.1 * ch["ref_peak_V"] for ch in metric["channels"])
    )


def refinement_score(error):
    # A dimensionless worst-channel score. Never change the acceptance criteria.
    return max(
        max(
            x["rmse_V"] / (0.0001 + 0.01 * x["ref_peak_V"]),
            x["first5_V"] / (0.00002 + 0.001 * x["ref_peak_V"]),
            x["max_V"] / (0.001 + 0.05 * x["ref_peak_V"]),
            x["rms_delta_V"] / (0.01 + 0.1 * x["ref_peak_V"]),
        )
        for m in [error, *error.get("uniform", [])]
        for x in m["channels"]
    )


def refined_trial(d, engine, a, cancel):
    """Retry moderately inaccurate stiff trajectories on the original output grid."""
    c = read(d / "case.json")
    first = trial(d, engine, a)
    if (
        first["status"] not in ("drift", "rejected")
        or not c["h"]
        or first["engine"] == "expression"
        or not first["variables"]
        or not (d / "fine.json").exists()
    ):
        return first
    score = refinement_score(first["error"])
    # A pulse entirely between output samples can have a very large peak
    # error at the first step size. Still test finer steps for small systems.
    pulse = (c.get("verify_native") and c["count"] * first["variables"] <= 300000
             and re.search(r"(?i)\bpulse\s*\(", (d / "input.cir").read_text(encoding="utf8")))
    if score > 32 and not pulse:
        return first
    history = []
    best = first
    for steps in (2, 4, 8):
        if cancel():
            raise InterruptedError("Stopped")
        if steps * c["count"] > 3000000 or steps * c["count"] * first["variables"] > 64000000:
            break
        # The previous solution remains intact if the finer run fails.
        with tempfile.TemporaryDirectory(dir=d) as scratch:
            tmp = Path(scratch)
            for name in ("case.json", "ng.npz", "fine.npz", "fine.json"):
                shutil.copyfile(d / name, tmp / name)
            try:
                row = trial(tmp, engine, a, substeps=steps)
            except (RuntimeError, ValueError, ArithmeticError, OSError) as exc:
                history.append({"substeps": steps, "reason": str(exc)[:240]})
                break
            value = refinement_score(row["error"])
            history.append(
                {
                    "substeps": steps,
                    "error": row["error"],
                    "status": row["status"],
                    "seconds": row["wall_s"],
                }
            )
            if value < score:
                for name in (
                    "candidate.bin",
                    "candidate.json",
                    "candidate.time.json",
                    "candidate.log",
                    "system.json",
                ):
                    (tmp / name).replace(d / name)
                best = row
            if row["status"] == "verified" or (value >= 0.95 * score and not pulse):
                break
            score = min(score, value)
    if history:
        best = dict(best)
        best["initial_grid"] = {k: first[k] for k in ("status", "error", "wall_s")}
        best["grid_trials"] = history
        if best["substeps"] > 1 and (d / "native.json").is_file():
            t, _, _, _ = reference_arrays(d)
            try:
                x, _ = measurements(d, c, "candidate", t, Model(a, c, None))
                u, _ = measurements(d, c, "native", t)
                best["vs_native"] = compare(x, u, c["nodes"])
            except (OSError, ValueError, ArithmeticError) as err:
                best["comparison_error"] = str(err)[:300]
    return best


def evaluate(
    d, engine, provider="codex", model=SOL, key="", attempts=2, replay=False, cancel=lambda: False
):
    c = read(d / "case.json")
    feedback = ""
    log = []
    for i in range(1, attempts + 1):
        if cancel():
            raise InterruptedError("Stopped")
        try:
            a = generate(d, provider, model, key, i, feedback, replay)
        except Exception as e:
            if log:
                log[-1]["retry_error"] = str(e)[:200]
                break
            raise
        if cancel():
            raise InterruptedError("Stopped")
        if c["negative"] or c["noise"]:
            row = {
                "status": "invalid input" if c["negative"] else "stochastic",
                "reason": "No deterministic comparison",
            }
        elif a.get("status") == "unsupported":
            row = {"status": "unsupported", "reason": str(a.get("reason", ""))[:500]}
        elif not (d / "ng.npz").exists():
            row = {"status": "no reference", "reason": "ngspice did not finish"}
        else:
            try:
                row = refined_trial(d, engine, a, cancel)
            except InterruptedError:
                raise
            except Exception as e:  # noqa: BLE001 - record failure and continue the independent run
                row = {"status": "rejected", "reason": str(e)[:400]}
        row["attempt"] = i
        log.append(row)
        write(d / f"trial-{i}.json", row)
        print(
            d.name,
            i,
            row["status"],
            row.get("error", {}).get("worst_V", row.get("reason", "")[:95]),
            flush=True,
        )
        if row["status"] != "rejected" and not (
            row["status"] == "drift"
            and (
                max(z["rms_delta_V"] / (z["ref_peak_V"] + 1e-8) for z in row["error"]["channels"]) > 0.05
                or re.search(r"(?i)\bpulse\s*\(", (d / "expanded.cir").read_text(encoding="utf8"))
            )
        ):
            break
        reason = (
            row.get("reason")
            or "Trajectory validation failed (voltages or RMS amplitudes). Recheck all component laws, source scaling, signs, initial conditions, loading and numerical coefficients. Measured residuals: "
            + json.dumps(row["error"]["channels"])
        )
        if row["status"] == "drift":
            reason += (
                "\nCheck periodic source edge times, explicit zero widths, timing units and repetition."
            )
        if (d / "bias.json").is_file():
            reason += "\nCheck consistency with the DC operating point, including source polarities and SI prefixes."
        if "dg/dz" in reason or "duplicate" in reason:
            reason += "\nUse unique names for all unknowns. Residuals must admit a Jacobian. Avoid floor or other discontinuities depending on unknowns. Explicit time-dependent sources may use floor."
        feedback = reason + "\n" + json.dumps(a, ensure_ascii=False)
    result = dict(log[-1], history=[r["status"] for r in log])
    write(d / "result.json", result)
    return result


def recover(d, engine):
    c = read(d / "case.json")
    b = benchmark_native(d)
    if (
        c["h"]
        and not c["noise"]
        and c.get("scheme") != "Radau5"
        and "native" in b
        and not b["native"]["delegated"]
        and any(x["rms_delta_V"] > 0.01 + 0.1 * x["ref_peak_V"] for x in b["native"]["error"]["channels"])
    ):
        write(d / "rodas4.metrics.json", b)
        retry_radau(d, engine)
        b = benchmark_native(d)
    return b
