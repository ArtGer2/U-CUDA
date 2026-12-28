"""Isolated ngspice DLL process. Never send commands from the language model."""

import ctypes as C
import os
import re
import sys
import time

import numpy as np

from cases import KICAD, Path, number, read, write


class Vec(C.Structure):
    _fields_ = [
        ("name", C.c_char_p),
        ("vtype", C.c_int),
        ("flags", C.c_short),
        ("data", C.POINTER(C.c_double)),
        ("comp", C.c_void_p),
        ("length", C.c_int),
    ]


def refine_tran(net, divisor=5):
    """Reduce only TMAX. PULSE and EXP can inherit their time constants from TSTEP."""

    def tighter(m):
        fields = m[1].split()
        uic = bool(fields) and fields[-1].lower() == "uic"
        suffix = [fields.pop()] if uic else []
        if not 2 <= len(fields) <= 4:
            raise ValueError("Invalid .tran parameters")
        step = number(fields[0])
        maximum = number(fields[3]) if len(fields) == 4 else step
        limit = min(step, maximum or step) / divisor
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError("Invalid .tran maximum step")
        start = fields[2] if len(fields) >= 3 else "0"
        return " ".join([".tran", *fields[:2], start, f"{limit:.16g}", *suffix])

    refined, count = re.subn(r"(?im)^\.tran[ \t]+([^;\r\n$]+?)(?=[ \t]*(?:[;$]|\r?$))", tighter, net)
    if count != 1:
        raise ValueError("Expected one .tran analysis")
    return refined


def run(folder, stage):
    cfg = read(folder / "case.json")
    os.chdir(cfg["base"])
    binpath = KICAD / "bin"
    _search = os.add_dll_directory(str(binpath))  # Keep the DLL search handle alive.
    ng = C.CDLL(str(binpath / "ngspice.dll"))
    ng.ngGet_Vec_Info.restype = C.POINTER(Vec)
    msgs = []

    @C.CFUNCTYPE(C.c_int, C.c_char_p, C.c_int, C.c_void_p)
    def log(s, i, p):
        if not s.startswith(b"stdout Reference") and len(msgs) < 50000:
            msgs.append(s.decode(errors="replace"))
        return 0

    @C.CFUNCTYPE(C.c_int, C.c_int, C.c_bool, C.c_bool, C.c_int, C.c_void_p)
    def stop(*args):
        msgs.append("ngspice exited")
        return 0

    def send(s):
        if ng.ngSpice_Command(C.create_string_buffer(s.encode())):
            raise ValueError(s)

    def vec(name):
        p = ng.ngGet_Vec_Info(name.encode())
        if not p or not 1 <= p.contents.length <= 20000000:
            raise ValueError("missing or oversized vector " + name)
        v = p.contents
        if v.data:
            return np.ctypeslib.as_array(v.data, (v.length,)).copy()
        if not v.comp:
            raise ValueError("empty vector " + name)
        return (
            np.ctypeslib.as_array(C.cast(v.comp, C.POINTER(C.c_double)), (v.length * 2,))
            .copy()
            .view("complex128")
        )

    if ng.ngSpice_Init(log, None, stop, None, None, None, None):
        raise ValueError("init")
    for lib in ("spice2poly", "analog", "digital", "xtradev"):
        cm = (KICAD / "lib/ngspice" / (lib + ".cm")).as_posix()
        short = C.create_unicode_buffer(4096)
        if C.windll.kernel32.GetShortPathNameW(cm, short, len(short)):
            cm = short.value.replace("\\", "/")
        send("codemodel " + cm)
    net = (folder / "input.cir").read_text(encoding="utf8")
    if cfg["ps"]:
        # ps translates libraries, psa also translates inline PSpice models.
        inline = re.search(r"(?im)^\s*\.model\s+\S+\s+vswitch\b", net)
        send("set ngbehavior=psa" if inline else "set ngbehavior=ps")
    if stage == "bias":
        # A separate DC run may supply initial guesses. Never send a transient trace.
        net = re.sub(r"(?im)^\s*\.save[ \t]+.*$", ".save all", net)
    if stage == "fine-gear":
        net = re.sub(r"(?im)^\.end\s*$", ".options itl4=500 itl1=500 method=gear maxord=2\n.end", net)
        stage = "fine"
    if stage == "fine":
        if cfg["h"]:
            # ngspice detects a hysteretic switch on its internal grid. Resolve
            # the dead-band crossing before testing an analytic event time.
            hysteresis = cfg.get("verify_native") and cfg["count"] <= 10000 and re.search(
                r"(?im)^\.model\s+\S+\s+sw\s*\([^)]*\bvh\s*=\s*[+]?(?:[1-9]|0*\.0*[1-9])", net
            )
            net = refine_tran(net, 100 if hysteresis else 5)
        net = re.sub(
            r"(?im)^\.end\s*$", ".options reltol=1e-7 vntol=1e-10 abstol=1e-14 chgtol=1e-18\n.end", net
        )
        (folder / "fine.cir").write_text(net, encoding="utf8")
    lines = [x.encode() for x in net.splitlines() if x.strip()]
    arr = (C.c_char_p * (len(lines) + 1))(*lines, None)
    start = time.perf_counter()
    if ng.ngSpice_Circ(arr):
        raise ValueError("load")
    if stage == "bias":
        send("op")
        ng.ngSpice_CurPlot.restype = C.c_char_p
        ng.ngSpice_AllVecs.restype = C.POINTER(C.c_char_p)
        plot = ng.ngSpice_CurPlot()
        if not plot or not plot.startswith(b"op"):
            raise ValueError("No operating point")
        names = ng.ngSpice_AllVecs(plot)
        if not names:
            raise ValueError("Missing operating point vectors")
        labels = []
        for i in range(4096):
            if not names[i]:
                break
            name = names[i].decode("ascii", "ignore")
            if re.fullmatch(r"[a-zA-Z0-9._/+:#~!()-]{1,120}", name):
                labels.append(name)
        points = {}
        for name in sorted(labels):
            x = vec(name)
            if len(x) == 1 and np.isrealobj(x) and np.isfinite(x[0]):
                points[name] = float(x[0])
        if not points or len(points) > 512:
            raise ValueError("Invalid or oversized DC result")
        write(folder / "bias.json", points)
        return
    if stage == "expand":
        send("listing expand")
        listing = re.findall(r"(?m)^stdout\s+\d+\s+:\s*(.+)$", "\n".join(msgs))
        if not any(line.strip().lower() != ".end" for line in listing):
            raise ValueError("empty listing")
        (folder / "expanded.cir").write_text("\n".join(listing) + "\n", encoding="utf8")
        return
    breakpoints = 0
    if stage == "fine" and cfg["h"] and (folder / "expanded.cir").is_file() and hasattr(ng, "ngSpice_SetBkpt"):
        from events import adc_breakpoints

        deck = (folder / "expanded.cir").read_text(encoding="utf8")
        ng.ngSpice_SetBkpt.argtypes = [C.c_double]
        ng.ngSpice_SetBkpt.restype = C.c_bool
        for when in adc_breakpoints(deck, cfg):
            if ng.ngSpice_SetBkpt(when):
                breakpoints += 1
    try:
        send("run")
        elapsed = time.perf_counter() - start
        freq = not cfg["h"]
        t = vec("frequency" if freq else "time").real
        if not np.isfinite(t).all() or len(t) < 2 or np.any(np.diff(t) < 0):
            raise ValueError("bad grid")
        y = np.stack([vec(n) for n in cfg["nodes"]], axis=1)
        if not np.isfinite(y).all():
            raise ValueError("nonfinite")
        raw = {}
        if freq:
            last = number(re.search(r"(?im)^\.ac\s+.*$", net)[0].split()[4])
            if t[-1] < last * (1 - 1.0e-6):
                raise ValueError("short AC sweep")
            grid = t
        else:
            if t[-1] < cfg["stop"] * (1 - 1e-9):
                raise ValueError("incomplete transient")
            grid = np.arange(1, cfg["count"] + 1) * cfg["h"]
            grid = grid[grid >= cfg["start"] - cfg["h"] * 1e-7]
            if len(grid) and t[0] > grid[0] + cfg["h"] * 1e-7 and cfg["start"] > 0:
                grid = grid[grid >= t[0]]
            if not len(grid):
                grid = np.array([cfg["stop"]])
            if t[0] > grid[0] + cfg["h"] * 1e-7:
                raise ValueError("initial point missing")
            if stage == "fine":
                # INTERP or compressed output can remove the very edges this run must check.
                card = re.search(r"(?im)^\.tran[ \t]+(.+)$", net)
                limit = number(card[1].split()[3])
                slack = max(limit * 1e-7, 16 * np.spacing(cfg["stop"]))
                if max(t[0] - cfg["start"], np.diff(t).max()) > limit + slack:
                    raise ValueError("ngspice did not retain the requested time resolution")
            raw = {"raw_t": t, "raw_y": y}
            y = np.stack([np.interp(grid, t, x) for x in y.T], axis=1)
        np.savez(folder / (stage + ".npz"), t=grid, y=y, **raw)
        write(
            folder / (stage + ".json"),
            {"solve_s": elapsed, "raw": len(t), "samples": len(grid), "last": float(t[-1]),
             "adc_breakpoints": breakpoints},
        )
    finally:
        print("\n".join(msgs[-8:])[-1200:])


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), sys.argv[2])
