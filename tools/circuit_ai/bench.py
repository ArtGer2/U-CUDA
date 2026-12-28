"""Repeat all accepted cases without inference. Preserve the initial run verbatim."""

import argparse
import shutil
import statistics
import tempfile

from cases import Path, copy_case, read, write
from evaluate import benchmark_native, trial
from flow import executable, result_dir, setup_env
from jobs import command, reference
from providers import REDUCERS, fingerprint, prompt
from report import csv_file


def repeat(src, worker, run):
    c = read(src / "case.json")
    r = read(src / "result.json")
    if r["status"] != "verified":
        raise ValueError("Not accepted")
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        d = Path(tmp)
        copy_case(src, d)
        for file in ("fine.json", "fine.npz"):
            shutil.copyfile(src / file, d / file)
        reference(d, "expand")
        if (src / "bias.json").is_file():
            reference(d, "bias")
        i = r["attempt"]
        a = read(src / f"answer-{i}.json")
        auto = bool(r.get("selection")) and a["provider"] == "reduce"
        if a["provider"] in REDUCERS:
            reference(d, "ng")
            command(d, "native", [worker, "native"])
        if auto:
            from reduction import eliminate, sparse_order, system

            s, order = system(d)
            if a["model"] == "sparse":
                order = sparse_order(s, order)
            if eliminate(d, order)[0] != a["answer"]:
                raise ValueError("Local reduction changed")
        else:
            text = (src / f"prompt-{i}.txt").read_text(encoding="utf8")
            expected = prompt(d, provider=a["provider"])
            if not (text == expected or text.startswith(expected + "\nPrevious rejected answer and diagnostic.")):
                raise ValueError("Expansion changed")
            if fingerprint(text, a["provider"], a["model"], d) != a["fingerprint"]:
                raise ValueError("Prompt mismatch")
        if a["provider"] not in REDUCERS:
            reference(d, "ng")
            command(d, "native", [worker, "native"])
        b = benchmark_native(d)
        delegated = b["native"]["delegated"]
        ai = trial(d, worker, a["answer"], substeps=r.get("substeps", 1))
        if ai["status"] != "verified":
            raise ValueError("No longer in tolerance")
        return {
            "case": src.name,
            "method": c.get("scheme", "Rodas4") if c["h"] else "AC",
            "engine": ai["engine"],
            "ng_s": b["ng"]["solve_s"],
            "native_s": None if delegated else b["native"]["solve_s"],
            "ai_s": ai["solve_s"],
            "ng_wall_s": b["ng_wall"],
            "native_wall_s": None if delegated else b["native"]["wall_s"],
            "ai_wall_s": ai["wall_s"],
            "ng_rmse_V": b["ng"]["error"]["worst_V"],
            "native_rmse_V": None if delegated else b["native"]["error"]["worst_V"],
            "ai_rmse_V": ai["error"]["worst_V"],
        }


def run(src, count, out):
    setup_env()
    worker = executable()
    out.mkdir(exist_ok=True, parents=True)
    from cases import inventory

    members, _ = inventory(src)
    names = [
        n
        for n in members
        if (src / n / "result.json").is_file() and read(src / n / "result.json")["status"] == "verified"
        and read(src / n / "result.json").get("engine") != "events"
    ]
    rows = []
    failed = []
    for i in range(count):
        for name in names:
            try:
                rows.append(dict(repeat(src / name, worker, out), run=i + 1))
            except Exception as e:  # noqa: BLE001 - record failure and continue the independent run
                failed.append({"case": name, "run": i + 1, "reason": str(e)[:400]})
                print("FAILED", name, e, flush=True)
            csv_file(out / "runs.csv", rows)
            write(out / "failures.json", failed)
    med = []
    for n in names:
        rr = [r for r in rows if r["case"] == n]
        if len(rr) != count:
            continue
        row = {
            k: statistics.median(r[k] for r in rr) if type(x) == float else x
            for k, x in rr[0].items()
            if k != "run"
        }
        for mode in ("ng", "native"):
            for t in ("_s", "_wall_s"):
                row["ratio_" + mode + t[:-2]] = (
                    row[mode + t] / row["ai" + t] if row[mode + t] is not None else None
                )
        med.append(row)
    csv_file(out / "medians.csv", med)
    if not med:
        raise RuntimeError("No valid repetitions")
    summary = {"repeats": count, "cases": len(med), "initial": len(names), "failures": len(failed)}
    for k in ("ng", "native", "ng_wall", "native_wall"):
        ratios = [r["ratio_" + k] for r in med if r["ratio_" + k] is not None]
        summary[k] = {
            "pairs": len(ratios),
            "median_ratio": statistics.median(ratios) if ratios else None,
            "faster": sum(x > 1 for x in ratios),
        }
    write(out / "stats.json", summary)
    print(summary)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", type=Path)
    parser.add_argument("--repeats", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    run(
        args.suite.resolve(),
        args.repeats,
        args.out.resolve() if args.out else result_dir(args.suite, "timings"),
    )
