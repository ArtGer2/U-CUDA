from arithmetic import Model
from cases import read, write
from evaluate import compare, measurements, reference_arrays, validation_error
from jobs import command


def device_check(d, exe, mode):
    c = read(d / "case.json")
    if not c["h"]:
        raise ValueError("AC uses CPU")
    tag = mode + "_gpu"
    if len(read(d / (mode + ".json"))["vars"]) > 64:
        write(d / (tag + ".time.json"), {"exit": 125, "seconds": 0})
        raise ValueError("CUDA comparison limited to 64 variables to bound compiler memory")
    r = read(d / "result.json") if mode == "candidate" else {"substeps": c.get("native_substeps", 1)}
    if mode == "candidate":
        a = read(d / f"answer-{r['attempt']}.json")["answer"]
        model = Model(a, dict(c, substeps=r.get("substeps", 1)), d)
        if not model.size:
            raise ValueError("direct output expression")
    else:
        model = None
    t, y, ref, fine = reference_arrays(d)
    command(d, tag, [exe, tag], timeout=420)
    x, meta = measurements(d, c, tag, t, model)
    cpu, _ = measurements(d, c, mode, t, model)
    meta.update(
        error=validation_error(d, c, tag, x, ref, fine, model, r.get("substeps", 1)),
        vs_cpu=compare(x, cpu, c["nodes"]),
        vs_ng=compare(x, y, c["nodes"]),
    )
    write(d / (tag + ".metrics.json"), meta)
    return meta
