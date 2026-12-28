"""CPU event solver for independently driven switches and feed-forward XSPICE blocks."""
import math
import re
import time

import numpy as np

from cases import number, write
from evaluate import accepted, compare, reference_arrays, validation_grid
from providers import state_tables

LIMIT = 50000


def require(ok, reason="Unsupported event network"):
    if not ok:
        raise ValueError(reason)


def applicable(d, c):
    return bool(c["h"] and re.search(r"(?im)^[as]\S+\s", (d / "expanded.cir").read_text(encoding="utf8")))


def parse(deck):
    require(len(deck) < 500000)
    models, devices, sources = {}, [], {}
    uic = False
    for line in deck.lower().splitlines():
        line = line.strip()
        if not line or line.startswith("*") or line == "kicad schematic":
            continue
        if line.startswith(".model "):
            match = re.fullmatch(r"\.model\s+(\S+)\s+(\w+)\s*\((.*)\)", line)
            require(match)
            name, kind, data = match.groups()
            args = {}
            while data.strip():
                match = re.match(r'\s*(\w+)\s*=\s*(\[[^]]+\]|"[^"]+"|[^\s,]+)[\s,]*', data)
                require(match and match[1] not in args)
                args[match[1]] = match[2]
                data = data[match.end():]
            models[name] = kind, args
        elif line.startswith(".tran "):
            uic = line.endswith(" uic")
        elif line.startswith(("v", "r", "c", "l", "s", "a")):
            if line.startswith("v"):
                _, n, g, expr = line.split(maxsplit=3)
                require(g == "0" and n not in sources and n != "0")
                sources[n] = source(expr)
            else:
                fields = line.replace("[", " ").replace("]", " ").split()
                groups = re.findall(r"\[([^]]*)\]", line)
                if line.startswith("a") and len(groups) == 2 and len(line.split("]")[1].split("[")[0].split()) == 2:
                    fields.insert(-1, "outputs=" + str(len(groups[1].split())))
                devices.append(fields)
        else:
            require(line == ".end", "Unsupported event card " + line.split()[0])
    require(0 < len(devices) <= 128 and len(sources) <= 64)
    return models, devices, sources, uic


def source(expr):
    match = re.fullmatch(r"(pulse|sin|pwl)\s*\((.*)\)", expr)
    if not match:
        return ("dc", [number(expr.removeprefix("dc ").strip())])
    kind = match[1]
    a = [number(x) for x in re.split(r"[\s,]+", match[2].strip())]
    if kind == "sin":
        require(3 <= len(a) <= 6 and a[2] > 0)
        a += [0.] * (6 - len(a))
        require(a[3] >= 0 and a[4] == 0)
    elif kind == "pulse":
        require(len(a) == 7 and min(a[3:5]) > 0 and a[2] >= 0 and a[5] >= 0 and sum(a[3:6]) <= a[6])
    else:
        require(4 <= len(a) <= 4096 and len(a) % 2 == 0 and np.all(np.diff(a[::2]) > 0))
    return kind, a


def sample(src, t):
    kind, a = src
    if kind == "dc":
        return np.full_like(t, a[0], dtype=float)
    if kind == "pwl":
        return np.interp(t, a[::2], a[1::2])
    if kind == "sin":
        return a[0] + a[1] * np.sin(math.tau * a[2] * np.maximum(t - a[3], 0) + math.radians(a[5]))
    low, high, delay, rise, fall, width, period = a
    phase = np.maximum(0, t - delay) % period
    return low + (high - low) * np.clip(np.minimum(phase / rise, (rise + width + fall - phase) / fall), 0, 1)


def edges(src, low, high, stop, initial=False):
    """Split at analytic threshold crossings, carrying memory through the dead band."""
    kind, a = src
    require(high >= low)
    v = sample(src, 0.)
    on = bool(v > high or (initial and v >= low))
    events = [(0., int(on))]
    if kind == "dc":
        return events
    if kind == "pwl":
        corners = a[::2]
    elif kind == "pulse":
        n = max(0, math.ceil((stop - a[2]) / a[6]))
        require(n <= LIMIT)
        corners = (a[2] + a[6] * np.arange(n)[:, None] + np.cumsum([0, a[3], a[5], a[4]])).ravel()
    else:
        # Extrema delimit monotone intervals. Bisect only intervals containing a crossing.
        n = max(0, math.ceil((stop - a[3]) * a[2] * 2)) + 2
        require(n <= LIMIT)
        corners = a[3] + ((.25 - a[5] / 360) % .5 + np.arange(n) * .5) / a[2]
        corners = np.r_[a[3], corners]
    times = np.unique(np.clip(np.r_[0., corners, stop], 0., stop))
    values = sample(src, times)
    for left, right, x, y in zip(times, times[1:], values, values[1:]):
        if not ((on and x >= low > y) or (not on and x <= high < y)):
            continue
        level = low if on else high
        if kind == "sin":
            for _ in range(44):
                mid = (left + right) / 2
                if (sample(src, mid) > level) == on:
                    left = mid
                else:
                    right = mid
            when = (left + right) / 2
        else:
            when = left + (level - x) * (right - left) / (y - x)
        on = not on
        events.append((float(when), int(on)))
    return events


def adc_breakpoints(deck, c):
    """Use only the original independent drivers and ADC thresholds, never measured outputs."""
    if not c.get("h") or "adc_bridge" not in deck.lower():
        return []
    try:
        # Digital outputs may be consumed in any order. Only input voltage
        # crossings matter here, not the state-machine truth table.
        models, devices, drivers, _ = parse(deck)
        roots = set()
        for fields in devices:
            if not fields[0].startswith("a") or len(fields) != 4 or fields[1] not in drivers:
                continue
            kind, args = models[fields[-1]]
            if kind != "adc_bridge":
                continue
            for key, default in (("in_low", "1"), ("in_high", "2")):
                level = number(args.get(key, default))
                for when, _ in edges(drivers[fields[1]], level, level, c["stop"])[1:]:
                    # Include a right-limit sample for comparators with a strict inequality.
                    eps = max(32 * math.ulp(when), min(1e-12, c["h"] * 1e-6))
                    roots.update((when, when + eps))
                    if len(roots) > 4096:
                        return []
        return sorted(x for x in roots if 0 < x < c["stop"])
    except (ValueError, KeyError, IndexError, ArithmeticError):
        return []


def network(models, devices, sources, uic, c, t):
    """Stamp v and capacitor currents as a linear function of (Vc, IL, 1)."""
    rails = {"0": 0., **{n: a[0] for n, (k, a) in sources.items() if k == "dc"}}
    nodes = sorted({n for line in devices for n in line[1:3]} - rails.keys())
    require(not (set(nodes) & sources.keys()) and len(nodes) <= 64)
    resistors, caps, coils, switches, changes = [], [], [], [], {}
    for name, pos, neg, value, *extra in devices:
        incidence = np.array([int(n == pos) - int(n == neg) for n in nodes], dtype=float)
        dc = rails.get(pos, 0.) - rails.get(neg, 0.)
        if name.startswith("s"):
            require(len(extra) in (2, 3) and extra[0] == "0" and value in sources)
            kind, args = models[extra[1]]
            require(kind == "sw" and set(args) <= {"vt", "vh", "ron", "roff"})
            vt, vh, ron, roff = (number(args.get(k, default)) for k, default in
                                 zip(("vt", "vh", "ron", "roff"), ("0", "0", "1", "1e12")))
            require(ron > 0 and roff > 0 and len(switches) < 8 and (len(extra) == 2 or extra[2] in ("on", "off")))
            for when, bit in edges(sources[value], vt - vh, vt + vh, c["stop"], extra[-1] == "on"):
                changes.setdefault(when, {})[len(switches)] = bit
            switches.append((incidence, dc, (roff, ron)))
        else:
            part = number(value)
            require(part > 0 and name[0] in "rlc")
            if name[0] == "r":
                require(not extra)
                resistors.append((incidence, dc, part))
            else:
                require(not extra or (len(extra) == 1 and extra[0].startswith("ic=")))
                (caps if name[0] == "c" else coils).append((incidence, dc, part, number(extra[0][3:]) if extra else 0.))
    nv, nc, nx = len(nodes), len(caps), len(caps) + len(coils)
    require(0 < len(changes) <= LIMIT and nx <= 32)
    state = np.array([item[3] for item in caps + coils])
    active = [0] * len(switches)
    cache = {}

    def topology():
        mat = np.zeros((nv + nc, nv + nc))
        rhs = np.zeros((nv + nc, nx + 1))
        for b, dc, r in resistors + [(b, dc, rs[i]) for (b, dc, rs), i in zip(switches, active)]:
            mat[:nv, :nv] += np.outer(b, b) / r
            rhs[:nv, -1] -= b * dc / r
        for j, (b, dc, _, _) in enumerate(caps):
            mat[nv+j, :nv] = mat[:nv, nv+j] = b
            rhs[nv+j, j] = 1
            rhs[nv+j, -1] = -dc
        for j, (b, _, _, _) in enumerate(coils, nc):
            rhs[:nv, j] = -b
        z = np.linalg.solve(mat, rhs)
        ode = np.empty((nx, nx+1))
        for j, (_, _, cap, _) in enumerate(caps):
            ode[j] = z[nv+j] / cap
        for j, (b, dc, coil, _) in enumerate(coils, nc):
            ode[j] = b @ z[:nv] / coil
            ode[j, -1] += dc / coil
        return z[:nv], ode

    output = np.empty((len(t), len(c["nodes"])))
    knots = sorted(changes)
    for start, end in zip(knots, knots[1:] + [c["stop"]]):
        for key, bit in changes[start].items():
            active[key] = bit
        key = tuple(active)
        if key not in cache:
            z, ode = topology()
            poles, modes = np.linalg.eig(ode[:, :-1])
            require(not nx or np.linalg.cond(modes) < 1e8, "Ill-conditioned modes")
            cache[key] = z, ode, poles, modes
        z, ode, poles, modes = cache[key]
        if start == 0 and not uic:
            state = np.linalg.solve(ode[:, :-1], -ode[:, -1])
        i = np.searchsorted(t, start)
        j = len(t) if end == c["stop"] else np.searchsorted(t, end)
        dt = np.r_[t[i:j], end] - start
        # Exact evolution of each linear mode, including an integrator at pole zero.
        phi = np.broadcast_to(dt[:, None], (len(dt), nx)).astype(poles.dtype)
        np.divide(np.expm1(dt[:, None] * poles), poles, out=phi, where=poles != 0)
        rates = np.linalg.solve(modes, ode @ np.r_[state, 1.])
        trajectory = state + ((phi * rates) @ modes.T).real
        state = trajectory[-1]
        for k, n in enumerate(c["nodes"]):
            node = n.lower()
            if node in sources:
                output[i:j, k] = sample(sources[node], t[i:j])
            elif node == "0":
                output[i:j, k] = 0
            else:
                row = z[nodes.index(node)]
                output[i:j, k] = trajectory[:-1] @ row[:-1] + row[-1]
    return output

def timeline(lines):
    bits = [None] * len(lines)
    changes = {}
    for i, events in enumerate(lines):
        for when, bit in events:
            changes.setdefault(when, {})[i] = bit
    require(len(changes) <= LIMIT)
    for when in sorted(changes):
        for i, bit in changes[when].items():
            bits[i] = bit
        yield when, bits


def state_machine(table, lines, count, initial):
    # First inputs form the lookup word, followed by clock and asynchronous reset.
    rules, codes = {}, {}
    width = len(lines) - 2
    for entry in table:
        left, right = entry.lower().split("->")
        fields = left.split()
        if len(fields) == width + count + 1:
            state = int(fields.pop(0))
            require(all(re.fullmatch("[01][sz]?", x) for x in fields[:count]))
            codes[state] = [int(x[0]) for x in fields[:count]]
            fields = fields[count:]
        require(len(fields) == width and all(x in ("0", "1") for x in fields) and codes)
        rules[state, tuple(map(int, fields))] = int(right)
    prev, state = 0, initial
    result = [[] for _ in range(count)]
    for when, word in timeline(lines):
        clk, reset = word[-2:]
        if reset:
            state = initial
        elif prev == 0 and clk == 1 and when > 0:
            state = rules[state, tuple(word[:-2])]
        prev = clk
        for seq, bit in zip(result, codes[state]):
            if not seq or bit != seq[-1][1]:
                seq.append((when, bit))
    return result


def digital(models, devices, sources, tables, c, t):
    stop = c["stop"]
    bits, waves = {}, {}
    pending = devices.copy()
    while pending:
        for line in pending:
            kind, args = models[line[-1]]
            ports = line[1:-1]
            def param(name, default="0"):
                return number(args.get(name, default))

            def delay(seq):
                out = []
                for when, b in seq:
                    if out and b == out[-1][1]:
                        continue
                    at = when + (param("rise_delay" if b else "fall_delay", "1n") if when else 0)
                    require(not out or at > out[-1][0], "Overlapping logic transitions")
                    out.append((at, b))
                return out

            if kind in ("d_pulldown", "d_pullup"):
                node, = ports
                outputs = {node: [(0., int(kind == "d_pullup"))]}
            elif kind in ("adc_bridge", "dac_bridge"):
                require(len(ports) == 2)
                src, dst = ports
                outputs = {}
                if kind == "adc_bridge":
                    require(src in sources)
                    outputs[dst] = delay(edges(sources[src], param("in_low", "1"), param("in_high", "2"), stop))
                else:
                    if src not in bits:
                        continue
                    require(dst not in waves and dst not in sources)
                    x, y = [], []
                    for when, b in bits[src]:
                        level = param("out_high", "1") if b else param("out_low")
                        if x:
                            require(when > x[-1])
                            x.append(when)
                            y.append(y[-1])
                            when += param("t_rise" if b else "t_fall", "1n")
                        x.append(when)
                        y.append(level)
                    waves[dst] = ("pwl", [v for pair in zip(x, y) for v in pair])
            elif kind == "d_pwm":
                if ports[0] == "%vd":
                    require(ports[2] == "0")
                    ports = [ports[1], ports[3]]
                src, dst = ports
                require(src in sources and param("frequency") > 0)
                period = 1 / param("frequency")
                start = -period * (param("init_phase") % 360) / 360
                require((stop - start) / period < LIMIT / 2)
                xs, ys = ([number(v) for v in args[k].strip("[]").split()] for k in ("cntl_array", "dc_array"))
                require(len(xs) == len(ys) >= 2 and np.all(np.diff(xs) > 0) and 0 < min(ys) <= max(ys) < 1)
                # XSPICE d_pwm starts low, then drives the last fraction
                # of a period high. It schedules its own breakpoints.
                seq = [(0., 0)]
                for when in np.arange(start, stop, period):
                    duty = np.interp(sample(sources[src], max(0., when)), xs, ys)
                    on = when + (1 - duty) * period
                    if on > 0:
                        seq.extend([(on, 1), (when + period, 0)])
                outputs = {dst: seq}
            elif kind == "d_state":
                require(ports[-1].startswith("outputs="))
                count = int(ports.pop().split("=")[1])
                require(0 < count <= len(ports) - 2)
                table = tables[args["state_file"].strip('"')]
                width = len(table[0].split("->")[0].split()) - 1
                require(width == len(ports) - 2)
                inputs = ports[:-count]
                if not all(n in bits for n in inputs):
                    continue
                seqs = state_machine(table, [bits[n] for n in inputs], count, int(param("reset_state")))
                outputs = {n: delay(seq) for n, seq in zip(ports[-count:], seqs)}
            else:
                require(kind in ("d_and", "d_nand", "d_or", "d_nor", "d_xor", "d_xnor", "d_buffer", "d_inverter"))
                if not all(n in bits for n in ports[:-1]):
                    continue
                seq = []
                for when, values in timeline([bits[n] for n in ports[:-1]]):
                    if kind in ("d_and", "d_nand"):
                        bit = all(values)
                    elif kind in ("d_or", "d_nor"):
                        bit = any(values)
                    else:
                        bit = sum(values) % 2
                    seq.append((when, int(bit) ^ int(kind in ("d_nand", "d_nor", "d_xnor", "d_inverter"))))
                outputs = {ports[-1]: delay(seq)}
            require(not bits.keys() & outputs.keys())
            bits.update(outputs)
            pending.remove(line)
            break
        else:
            raise ValueError("Unresolved digital input or feedback")
    sources.update(waves)
    return np.column_stack([sample(sources[n.lower()], t) for n in c["nodes"]])


def solve(program, c, t):
    models, devices, sources, uic = parse(program["deck"])
    require(c["h"] > 0 and c["stop"] > 0 and len(t) and t[0] >= 0 and np.all(np.diff(t) >= 0))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if all(line[0].startswith("a") for line in devices):
            return digital(models, devices, sources, program["tables"], c, t)
        require(not any(line[0].startswith("a") for line in devices), "Mixed feedback network")
        return network(models, devices, sources, uic, c, t)


def trial(d, c):
    deck = (d / "expanded.cir").read_text(encoding="utf8")
    program = {"deck": deck, "tables": {k.lower(): v for k, v in state_tables(d, deck).items()}}
    t, _, ref, fine = reference_arrays(d)
    require(fine, "No fine reference")
    grid, target = validation_grid(d, c, 1)
    start = time.perf_counter()
    y = solve(program, c, t)
    elapsed = time.perf_counter() - start
    metric = compare(solve(program, c, grid), target, c["nodes"], grid)
    metric.update(coverage={"start": float(grid[0]), "stop": float(grid[-1]), "substeps": 1},
                  uniform=[compare(y, ref, c["nodes"])])
    ok = accepted(metric)
    if ok:
        write(d / "events.json", program)
    return dict(status="verified" if ok else "rejected", engine="events", wall_s=elapsed, solve_s=elapsed,
                error=metric, substeps=1, attempt=0)
