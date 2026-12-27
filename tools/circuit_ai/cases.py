"""Build the reproducible local PR222 + RoundTrip test set or import a new deck."""

import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KICAD = Path(os.environ.get("KICAD10", r"C:\Program Files\KiCad\10.0"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def number(token):
    m = re.fullmatch(r"([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)(meg|[fpnumkgt])?[a-z]*", token.lower())
    if not m:
        raise ValueError("Invalid time " + token)
    return float(m[1]) * {
        "f": 1e-15,
        "p": 1e-12,
        "n": 1e-9,
        "u": 1e-6,
        "m": 1e-3,
        "k": 1e3,
        "meg": 1e6,
        "g": 1e9,
        "t": 1e12,
    }.get(m[2], 1.0)


def load_source(path):
    if path.suffix.lower() == ".kicad_sch":
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            fn = Path(d) / "input.cir"
            subprocess.run(
                [
                    KICAD / "bin/kicad-cli.exe",
                    "sch",
                    "export",
                    "netlist",
                    "--format",
                    "spice",
                    "-o",
                    fn,
                    path,
                ],
                check=True,
                capture_output=True,
                timeout=100,
            )
            return fn.read_text(encoding="utf-8-sig")
    return path.read_text(encoding="utf-8-sig")


def pin_ibis(net, folder):
    """KiCad regenerates the IBIS directory on later exports of unrelated circuits."""

    def freeze(match):
        spec = Path(match[1])
        if not spec.is_absolute() or spec.parent.name.lower() != "ibis" or not spec.is_file():
            return match[0]
        dest = folder / "ibis" / spec.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.resolve() != spec.resolve():
            shutil.copyfile(spec, dest)
        return '.include "' + dest.resolve().as_posix() + '"'

    return re.sub(r'(?im)^[ \t]*\.include[ \t]+"([^"\r\n]+\.cache)"[ \t]*$', freeze, net)


def workbook(path, net, analysis):
    """Read only the selected analysis and voltage references. Never execute workbook commands."""
    project = path.with_suffix(".kicad_pro")
    sim = read(project).get("schematic", {}).get("ngspice", {}) if project.is_file() else {}
    name = sim.get("workbook_filename") or path.with_suffix(".wbk").name
    file = path.parent / name
    ps = sim.get("model_mode") == 2
    if (
        not file.is_file()
        or file.suffix.lower() != ".wbk"
        or not file.resolve().is_relative_to(path.parent.resolve())
        or file.stat().st_size > 4000000
    ):
        return analysis, [], ps
    data = read(file)
    current = re.search(r"(?im)^\s*\.(tran|ac)\s", "." + analysis.strip().lstrip(".") if analysis else net)
    for tab in data.get("tabs", [data]):
        for command in tab.get("commands", []):
            line = command.split("\n", 1)[0].strip()
            m = re.fullmatch(r"(?i)\.(tran|ac)[ \t]+[A-Za-z0-9.e+ \t-]+", line)
            if not m or (current and m[1].lower() != current[1].lower()):
                continue
            if not current:
                analysis = line
            signals = " ".join(t.get("signal", "") for t in tab.get("traces", []))
            return analysis, re.findall(r"(?i)\bv\(([^(), ]+)\)", signals), ps
    return analysis, [], ps


def normalize_model_groups(text):
    # KiCad rejects nested braces in PSpice .model arithmetic. Preserve the outer expression.
    def line(match):
        return re.sub(
            r"\{([a-z0-9._ +*/()-]+)\{([a-z0-9._ +*/()-]+)\}\}", r"{\1(\2)}", match[0], flags=re.IGNORECASE
        )

    return re.sub(r"(?im)^[ \t]*\.model[ \t]+.*$", line, text)


def compatible_export(path, folder, err):
    """Limit a second export to local copies of explicitly referenced libraries."""
    if err.returncode != 2 or b"simulation model" not in err.stderr:
        raise err
    refs = path.read_text(encoding="utf-8-sig").lower()
    files = [
        f
        for f in path.parent.iterdir()
        if f.suffix.lower() in (".lib", ".model", ".mod", ".sub")
        and f.name.lower() in refs
        and f.is_file()
        and not f.is_symlink()
    ]
    if sum(f.stat().st_size for f in files) > 32 * 1024 * 1024:
        raise err
    fixed = {}
    for f in files:
        text = f.read_bytes().decode("latin1")
        new = normalize_model_groups(text)
        if new != text:
            fixed[f] = new
    if not fixed:
        raise err
    stage = folder / "kicad_compat"
    stage.mkdir(exist_ok=False, parents=True)
    for f in [path, path.with_suffix(".kicad_pro"), *files]:
        if f in fixed:
            (stage / f.name).write_bytes(fixed[f].encode("latin1"))
        elif f.is_file():
            shutil.copyfile(f, stage / f.name)
    return load_source(stage / path.name)


def default_nodes(net):
    # Prefer named external nets over generated internal capacitor nodes.
    nets = []
    for line in net.splitlines():
        if not re.match(r"(?i)^[rclvidqmx]\S+\s", line):
            continue
        fields = line.split()
        if line[0].lower() == "x":
            limit = next(
                (i for i, word in enumerate(fields) if "=" in word or word.lower() == "params:"),
                len(fields),
            )
            ends = fields[1 : limit - 1]
        else:
            ends = fields[1:3]
        nets.extend(
            x
            for x in ends
            if re.fullmatch(r"(?i)/?[a-z][a-z0-9_.-]*", x)
            and not x.lower().lstrip("/").startswith(("net-", "gnd", "vdd", "vss", "vcc", "vee"))
        )
    named = list(dict.fromkeys(nets))
    return (
        named
        if 0 < len(named) <= 64
        else [
            l.split()[1]
            for l in net.splitlines()
            if re.match(r"^[cClL]\S+\s+\S+", l) and l.split()[1].lower() not in ("0", "gnd")
        ]
    )


def prepare(folder, path, nodes=None, name=None, ps=False, analysis="", negative=False):
    compat = False
    try:
        net = load_source(path)
    except subprocess.CalledProcessError as err:
        net = compatible_export(path, folder, err)
        compat = True
    probes = []
    if path.suffix.lower() == ".kicad_sch":
        analysis, probes, project_ps = workbook(path, net, analysis)
        ps = ps or project_ps or compat
    if analysis and not re.fullmatch(r"(?i)\.?(?:ac|tran)[ \t]+[A-Za-z0-9.e+ \t-]+", analysis.strip()):
        raise ValueError("Specify one .tran or .ac card")
    net = re.sub(r"(?ims)^[ \t]*\.control\b.*?^[ \t]*\.endc[^\n]*", "", net)
    if re.search(r"(?im)^[ \t]*\.(control|endc)\b", net):
        raise ValueError("Unclosed SPICE control block")
    if analysis:
        net = re.sub(r"(?im)^\s*\.(?:tran|ac)\s+.*$", "", net) + "\n." + analysis.strip().lstrip(".") + "\n"
    if not nodes:
        nodes = re.findall(
            r"(?i)\bv\(([^(), ]+)\)",
            " ".join(s for s in net.splitlines() if s.lower().startswith((".save ", ".probe "))),
        )
        if not nodes:
            labels = {
                part.lower()
                for line in net.splitlines()
                if not line.startswith(("*", "."))
                for part in line.split()[1:]
            }
            nodes = [
                "/" + n if n.lower() not in labels and "/" + n.lower() in labels else n for n in probes
            ] or default_nodes(net)
    nodes = list(dict.fromkeys(s.lower() for s in nodes))
    if not nodes or len(nodes) > 64 or any(not re.fullmatch(r"[a-z0-9_./:+$!~@#-]+", s) for s in nodes):
        raise ValueError("Specify voltage nodes separated by spaces")
    net = re.sub(r"(?im)^\s*\.(?:probe|save|end)\b[^\n]*", "", net)
    tran = re.search(r"(?im)^\.tran\s+(.+)$", net)
    if tran:
        net = re.sub(r"(?im)^\.ac\s+.*$", "", net)
        parts = tran[1].lower().split()
        h, stop = map(number, parts[:2])
        start = number(parts[2]) if len(parts) > 2 and parts[2] != "uic" else 0
        if not math.isfinite(stop) or not 0 < h <= stop:
            raise ValueError("Invalid .tran range")
        count = int(stop / h + 1e-8)
        if not 0 < h <= stop or not 1 <= count <= 3000000 or not 0 <= start < stop:
            raise ValueError("Invalid .tran range")
    elif re.search(r"(?im)^\.ac\s+", net):
        h = stop = start = count = 0
    else:
        raise ValueError("Provide a .tran or .ac analysis")
    net = net.strip() + "\n.save " + " ".join("v(" + s + ")" for s in nodes) + "\n.end\n"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "input.cir").write_text(pin_ibis(net, folder), encoding="utf8")
    cfg = {
        "name": name or path.stem,
        "source": str(path.resolve()),
        "base": str(path.parent.resolve()),
        "ps": ps,
        "nodes": nodes,
        "h": h,
        "stop": stop,
        "start": start,
        "count": count,
        "negative": negative,
        "noise": bool(re.search(r"\btr(?:noise|random)\s*\(", net, re.IGNORECASE)),
    }
    if compat:
        cfg["compat_export"] = True
    write(folder / "case.json", cfg)
    return cfg


def inventory(src):
    if src.is_file() and src.name.lower() != "suite.json":
        if src.stem in ("", ".", ".."):
            raise ValueError("Invalid source filename")
        return [src.stem], None
    parent = src if src.is_dir() else src.parent
    names = read(parent / "suite.json")
    if (
        not isinstance(names, list)
        or not 1 <= len(names) <= 5000
        or any(
            not isinstance(n, str) or not re.fullmatch(r"[\w -][\w .-]{0,125}", n) or n[-1] in " ."
            for n in names
        )
        or len({n.casefold() for n in names}) != len(names)
    ):
        raise ValueError("Invalid or duplicate suite member")
    return names, parent


def copy_case(source, d):
    cfg = read(source / "case.json")
    if not Path(cfg["base"]).is_dir():
        raise ValueError("Local SPICE model directory missing")
    deck = (source / "input.cir").read_text(encoding="utf8")
    if re.search(r"(?im)^\s*\.(control|endc)\b", deck):
        raise ValueError("Control block in inventory")
    (d / "input.cir").write_text(pin_ibis(deck, d), encoding="utf8")
    write(d / "case.json", cfg)


def suite(dest, previous, tests):
    names = []
    for src in sorted(previous.glob("*/ref.cir")):
        n, _end, nodes = read(src.parent / "cfg.json")
        prepare(dest / n, src, nodes, n, n in ("power_supply", "royer1", "hv_converter", "Q17ng"))
        names.append(n)
    inputs = tests / "inputs"
    sources = {x.stem: x for x in inputs.rglob("*.cir")}
    for p in inputs.glob("*/*.kicad_sch"):
        sources.setdefault(p.stem, p)
    for n, p in sorted(sources.items()):
        if n in ("oldB", "oldPoly", "lorenz_reference"):
            nodes = ["n_u", "n_v", "n_w"]
        elif n in ("C10", "M10") or p.suffix == ".kicad_sch" or n in ("Lorenz", "Rossler", "Decay", "Chen"):
            nodes = ["x", "y", "z"]
        else:
            nodes = {
                "Bandpass": ["out"],
                "DoubleRC": ["y", "z"],
                "RLparallel": ["y"],
                "VCVS": ["z"],
                "Diodes": ["x", "y"],
                "VDMOS": ["x"],
                "Xspice": ["out"],
                "RLCring": ["x"],
                "PulseN": ["out"],
                "Pulse201": ["out"],
                "Noise": ["out"],
            }.get(n)
        prepare(dest / n, p, nodes, n, negative=n in ("InvalidNP", "InvalidM"))
        names.append(n)
    write(dest / "suite.json", names)
    print(len(names), names)


if __name__ == "__main__":
    suite(*(Path(x).resolve() for x in sys.argv[1:]))
