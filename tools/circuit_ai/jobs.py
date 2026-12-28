import shutil
import subprocess
import sys
import time

from cases import HERE, read, write


def command(d, label, cmd, timeout=1400):
    t = time.perf_counter()
    log = d / (label + ".log")
    with log.open("wb") as f:
        try:
            rc = subprocess.run(
                cmd, check=False, cwd=d, stdout=f, stderr=subprocess.STDOUT, timeout=timeout
            ).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    meta = {"seconds": time.perf_counter() - t, "exit": rc}
    write(d / (label + ".time.json"), meta)
    print(label, d.name, rc, round(meta["seconds"], 3), flush=True)
    if rc:
        raise RuntimeError(f"{label} [{rc}] " + log.read_text(encoding="utf8", errors="replace")[-350:])
    return meta


def reference(d, stage, timeout=1400):
    return command(
        d,
        "fine" if stage == "fine-gear" else stage,
        [sys.executable, HERE / "spice.py", d, stage],
        timeout=timeout,
    )


def strict_reference(d, notify=print):
    # For stiff transients, leave time for a second integration method when the first stalls.
    config = read(d / "case.json")
    tran = config["h"]
    normal = d / "ng.time.json"
    budget = min(1400, max(60, 40 * read(normal)["seconds"])) if tran and normal.exists() else 1400
    # Interactive import already has a complete solution. Limit speculative
    # refinement, never truncate the requested interval or relax tolerances.
    if config.get("verify_native"):
        budget = min(budget, 180)
    try:
        reference(d, "fine", timeout=budget)
    except RuntimeError:
        if not tran or (read(d / "fine.time.json")["exit"] == 124 and budget in (180, 1400)):
            raise
        for ext in (".log", ".time.json", ".cir", ".npz", ".json"):
            path = d / ("fine" + ext)
            if path.exists():
                path.replace(d / ("first-fine" + ext))
        notify("Повтор уточнённого расчёта методом Gear второго порядка")
        reference(d, "fine-gear", timeout=budget)
        write(d / "fine-method.json", {"stage": "fine-gear"})


def native(d, engine):
    c = read(d / "case.json")
    try:
        return command(d, "native", [engine, "native"])
    except RuntimeError as err:
        if "non-finite trajectory" not in str(err) or c.get("scheme") == "Radau5":
            raise
        return retry_radau(d, engine)


def retry_radau(d, engine):
    c = read(d / "case.json")
    c["scheme"] = "Radau5"
    write(d / "case.json", c)
    for ext in (".log", ".time.json"):
        shutil.copyfile(d / ("native" + ext), d / ("rodas4" + ext))
    return command(d, "native", [engine, "native"])
