"""Offline sensitivity study for inconclusive cases. Does not change the original verdict."""
import argparse
import re
import tempfile
from pathlib import Path

import numpy as np

from cases import copy_case, inventory, read, write
from evaluate import compare, measurements, raw_trace, reference_arrays
from flow import executable, expand, result_dir, setup_env
from jobs import native, reference, strict_reference
from report import csv_file
from statistical_check import assess


def extended_case(c, net, factor):
    if (factor not in (4, 16) or not c.get("verify_native") or c["noise"] or c["negative"]
            or not c["h"] or c["start"] or c["count"] * factor > 2_000_000
            or not np.isclose(c["stop"], c["h"] * c["count"], atol=0, rtol=1e-12)):
        raise ValueError("Expected a complete deterministic time grid starting at zero")
    cards = "\n".join(line.split(";")[0] for line in net.splitlines() if not line.lstrip().startswith("*"))
    if re.search(r"(?im)^[ \t]*[iv]\S+\s+.*\b(?:pulse|sin|exp|pwl|am|sffm|trnoise|trrandom)\s*\(", cards):
        raise ValueError("Check time-dependent sources separately before extending the stop time")
    cfg = dict(c, stop=c["stop"] * factor, count=c["count"] * factor)
    deck, count = re.subn(r"(?im)^(\.tran[ \t]+\S+[ \t]+)\S+", lambda m: m[1]+str(cfg["stop"]), net)
    if count != 1:
        raise ValueError("Expected a single transient analysis")
    return cfg, deck


def observe(src, out, factor):
    original = read(src / "case.json")
    previous = read(src / "statistics.json")
    if previous["status"] != "inconclusive" or previous["source"] != "native":
        raise ValueError("Requires an inconclusive native trajectory")
    with tempfile.TemporaryDirectory(dir=out) as folder:
        d = Path(folder)
        copy_case(src, d)
        cfg, net = extended_case(original, (d / "input.cir").read_text(encoding="utf8"), factor)
        write(d / "case.json", cfg)
        (d / "input.cir").write_text(net, encoding="utf8")
        expand(d)
        # Reject changes to a library or to any device during expansion.
        def cards(path):
            return [s.strip() for s in (path / "expanded.cir").read_text(encoding="utf8").splitlines()
                    if not s.lstrip().lower().startswith(".tran")]
        if cards(d) != cards(src):
            raise ValueError("Expanded circuit changed")
        reference(d, "ng")
        strict_reference(d)
        native(d, executable())
        t, regular, fine, completed = reference_arrays(d)
        x, meta = measurements(d, cfg, "native", t)
        if (not completed or meta.get("delegated") or len(t) != cfg["count"]
                or not np.allclose(t, cfg["h"] * np.arange(1, len(t)+1), atol=0., rtol=1e-12)):
            raise ValueError("Incomplete observation")
        # Keep the original duration of the initial-condition check fixed.
        stop = original["stop"] / 20
        times, volts = raw_trace(d, "fine", cfg)
        i = np.searchsorted(times, stop, side="right") + 1
        times, volts = times[:i].copy(), volts[:i].copy()
        if times[0] > cfg["h"] or times[-1] < stop:
            raise ValueError("Missing initial segment")
        grid = np.unique(np.r_[times[times <= stop], t[t <= stop], stop])
        target = np.column_stack([np.interp(grid, times, v) for v in volts.T])
        values, _ = measurements(d, cfg, "native", grid, interpolate=True)
        m = compare(values, target, cfg["nodes"], grid)
        prefix = all(ch["rmse_V"] <= 2e-5 + .001*ch["ref_peak_V"] for ch in m["channels"])
        st = assess(x, regular, fine, cfg["nodes"], dict(ok=prefix, stop_s=stop, rmse_V=m["worst_V"]))
        st.update(original_stop_s=original["stop"], stop_s=cfg["stop"], factor=factor,
                  source="native", diagnostic_only=True, step_s=cfg["h"])
        write(out / (src.name+".json"), st)
        return st


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--factor", type=int, choices=[4, 16], default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    setup_env()
    cases, root = inventory(args.suite.resolve())
    if not root:
        parser.error("Provide a suite folder or suite.json")
    out = result_dir(args.out or root.parent, "observation-x"+str(args.factor))
    rows = []
    failed = []
    for name in cases:
        d = root / name
        if not (d / "statistics.json").is_file() or read(d / "statistics.json")["status"] != "inconclusive":
            continue
        try:
            st = observe(d, out, args.factor)
            rows.append(dict(case=name, factor=args.factor, stop_s=st["stop_s"], status=st["status"],
                             reason=st["reason"], initial_s=st["early"]["stop_s"], initial_ok=st["early"]["ok"]))
            print(name, st["status"], flush=True)
        except (ValueError, RuntimeError, KeyError, OSError, ArithmeticError) as err:
            failed.append(dict(case=name, reason=str(err)[:300]))
        csv_file(out / "summary.csv", rows)
        write(out / "failures.json", failed)
    print(out)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
