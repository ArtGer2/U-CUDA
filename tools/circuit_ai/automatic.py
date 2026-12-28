"""Local verification and choice of a solver for a single imported netlist."""
import math
import re
import shutil
import statistics
import tempfile
from pathlib import Path

from cases import read, write
from evaluate import accepted, benchmark_native, has_coverage, refined_trial, refinement_score, trial
from jobs import command
from reduction import eliminate, sparse_order, system


def unforced(d, c):
    """Zero bias is an exact solution of an unexcited RLC / junction network.

    An isolated gate can leave its Jacobian singular. Do not ground the gate
    or claim this describes any driven operation of the transistor.
    """
    if not c["h"] or not (d / "bias.json").is_file() or c["negative"] or c["noise"]:
        return False
    bias = read(d / "bias.json")
    if not bias or not all(math.isfinite(v) and abs(v) < 1e-14 for v in bias.values()):
        return False
    active = False
    for line in (d / "expanded.cir").read_text(encoding="utf8").lower().splitlines():
        line = line.strip()
        if not line or line.startswith("*") or line in ("kicad schematic", ".end"):
            continue
        if re.search(r"\b(?:ic|uic|time|temper|temp|trnoise|trrandom)\b", line):
            return False
        if line.startswith(".tran ") or re.fullmatch(r"\.model\s+\S+\s+(vdmos[np]?|[np]mos|d)\s*\([^()]*\)", line):
            continue
        if not re.fullmatch(r"[rlcdm]\S+\s+[\w./:+\-\s=]+", line):
            return False
        active |= line[0] in "dm"
    return active and all(n in bias for n in c["nodes"])


def eligible(c, result):
    if not result or result.get("delegated", False) or not result.get("error"):
        return False
    if not math.isfinite(result.get("wall_s", math.inf)) or result["wall_s"] <= 0:
        return False
    error = result["error"]
    if not has_coverage(c, error) or not accepted(error):
        return False
    if c["h"]:
        span = error["coverage"]
        if not c["start"] <= span.get("start", math.inf) <= c["start"] + c["h"]:
            return False
        if span.get("substeps") != result.get("substeps", 1):
            return False
    return all(
        [ch["node"] for ch in metric["channels"]] == c["nodes"]
        for metric in (error, *error.get("uniform", []))
    )


def measure(first, repeat, valid, cancel):
    """Measure CPU worker time with compilation and output evaluation."""
    times = [first["wall_s"]]
    if times[0] <= 1:
        for _ in range(2):
            if cancel():
                raise InterruptedError("Stopped")
            row = repeat()
            if not valid(row):
                raise ValueError("Повторный расчёт вышел за пределы допуска.")
            times.append(row["wall_s"])
    return times


def choose(times):
    # Stable tie break: keep the original parameterised model.
    return min(times, key=lambda k: (statistics.median(times[k]), k != "native")) if times else "ngspice"


def refine_native(d, worker, c, base, notify, cancel):
    """Keep the original output grid. Commit a new step only after a full pass."""
    row = base.get("native", {})
    if (not c["h"] or not row or row.get("delegated") or eligible(c, row)
            or row["error"]["short"] or c.get("native_substeps", 1) != 1):
        return base
    score = refinement_score(row["error"])
    history = []
    for steps in (2, 4, 8):
        if cancel():
            raise InterruptedError("Stopped")
        # A finer native run is optional. Avoid multiplying the cost of a long
        # transient or looping through the same divergence at every step size.
        # A failed coarse step can spend most of its time in Newton retries.
        # Estimate the next doubling from the most recent measured run.
        previous_s = history[-1]["seconds"] if history else row["wall_s"]
        if c["count"] * steps * row["variables"] > 3_000_000 or previous_s * 2 > 20:
            break
        notify(f"Исходная ДАУ · {steps} внутренних шага на отсчёт")
        with tempfile.TemporaryDirectory(dir=d) as folder:
            tmp = Path(folder)
            for name in ("input.cir", "expanded.cir", "ng.npz", "fine.npz", "ng.json", "fine.json",
                         "ng.time.json"):
                shutil.copyfile(d / name, tmp / name)
            write(tmp / "case.json", dict(c, native_substeps=steps))
            try:
                command(tmp, "native", [worker, "native"])
                b = benchmark_native(tmp)
                refined = b["native"]
                value = refinement_score(refined["error"])
                history.append({"substeps": steps, "score": value, "seconds": refined["wall_s"]})
                if eligible(c, refined):
                    for name in ("native.bin", "native.log", "native.json", "native.time.json",
                                 "native-system.json", "case.json"):
                        (tmp / name).replace(d / name)
                    b["original_native"] = row
                    base = b
                    break
                if value >= score:
                    break
                score = value
            except (RuntimeError, ValueError, KeyError, ArithmeticError, OSError) as exc:
                history.append({"substeps": steps, "reason": str(exc)[:240]})
                break
    if history:
        base["native_trials"] = history
        write(d / "base.json", base)
    return base


def local_check(d, worker, notify=print, cancel=lambda: False):
    c = read(d / "case.json")
    b = read(d / "base.json") if (d / "base.json").exists() else {}
    times, reasons = {}, {}
    candidates = {}
    decision = {"times_s": times, "errors": reasons}
    result = {"status": "unsupported", "attempt": 0}
    if c["negative"]:
        result["status"] = "invalid input"
    elif c["noise"]:
        result["status"] = "stochastic"
    elif not b:
        result["status"] = "no reference"
    elif not b["fine"]:
        result["status"] = "single reference"
        if (d / "derive.time.json").exists() and read(d / "derive.time.json")["exit"]:
            reasons["native"] = (d / "derive.log").read_text(encoding="utf-8", errors="replace")[-320:]
            result["status"] = "unsupported"
    else:
        b = refine_native(d, worker, c, b, notify, cancel)
        c = read(d / "case.json")
        native = b.get("native")
        if eligible(c, native):
            times["native"] = [native["wall_s"]]
        elif not native:
            reasons["native"] = b.get("native_error", "Нет исходных уравнений")
        else:
            reasons["native"] = "Исходная система не прошла проверку всех выходов."

        with tempfile.TemporaryDirectory(dir=d) as tmp:
            root = Path(tmp)
            if c["h"] and (d / "native-system.json").is_file():
                try:
                    raw, names = system(d)
                    orders = {"original": names, "sparse": sparse_order(raw, names)}
                except ValueError as exc:
                    reasons["reduction"] = str(exc)
                    orders = {}
                seen = []
                for key, order in orders.items():
                    if cancel():
                        raise InterruptedError("Stopped")
                    try:
                        if key != "original" and order == names:
                            continue
                        answer, log = eliminate(d, order)
                        if answer in seen:
                            continue
                        seen.append(answer)
                        work = root / key
                        work.mkdir()
                        for fn in ("case.json", "input.cir", "ng.npz", "fine.npz", "fine.json"):
                            shutil.copyfile(d / fn, work / fn)
                        notify(f"Проверка сокращения {key} · исключено переменных {len(log)}")
                        row = refined_trial(work, worker, answer, cancel)
                        candidates[key] = (row, answer, log, work)
                        if row["status"] == "verified" and eligible(c, row):
                            times[key] = [row["wall_s"]]
                        else:
                            reasons[key] = "Нарушен допуск по сигналам."
                    except InterruptedError:
                        raise
                    except (ValueError, KeyError, ArithmeticError, RuntimeError, OSError, SyntaxError) as e:
                        reasons[key] = str(e)[:250]

            if len(times) > 1:
                notify("Сравнение времени проверенных вариантов")
                for key in list(times):
                    try:
                        if key == "native":
                            def again():
                                command(d, "native", [worker, "native"])
                                latest = benchmark_native(d)
                                for name in ("native_trials", "original_native"):
                                    if name in b:
                                        latest[name] = b[name]
                                write(d / "base.json", latest)
                                return latest["native"]

                            times[key] = measure(native, again, lambda x: eligible(c, x), cancel)
                        else:
                            row, answer, _, work = candidates[key]
                            times[key] = measure(
                                row,
                                lambda: trial(work, worker, answer, substeps=row["substeps"]),
                                lambda x: x["status"] == "verified" and eligible(c, x),
                                cancel,
                            )
                    except InterruptedError:
                        raise
                    except (ValueError, KeyError, ArithmeticError, RuntimeError, OSError) as exc:
                        del times[key]
                        reasons[key] = str(exc)[:250]
                        candidates.pop(key, None)

            winner = choose(times)
            decision["chosen"] = winner
            if b.get("native_trials"):
                decision["native_trials"] = b["native_trials"]
            # Keep the fastest tested reduction for the CPU/GPU comparison even
            # when the original native model wins. Never export a losing answer.
            reduced = {k: v for k, v in times.items() if k != "native"}
            pick = choose(reduced) if reduced else next(iter(candidates), None)
            if pick:
                result, answer, log, work = candidates[pick]
                result["attempt"] = 1
                write(d / "answer-1.json", dict(provider="reduce", model=pick, answer=answer, elapsed_s=0))
                write(d / "substitutions.json", log)
                for f in work.iterdir():
                    if f.name == "system.json" or f.name.startswith("candidate."):
                        f.replace(d / f.name)
            elif winner == "native":
                result["reason"] = "Выбрана проверенная исходная система U-CUDA."
            else:
                result["reason"] = "Нет подтверждённой модели U-CUDA."
    decision.setdefault("chosen", "ngspice" if b and not c["negative"] else "none")
    result["selection"] = decision
    write(d / "result.json", result)
    return result


def try_ai(d, c, worker, model, attempts, cancel, cache, decision):
    """Use a separate workspace so a rejected AI answer cannot overwrite a local model."""
    from evaluate import evaluate

    info = decision["ai"] = {"model": model, "replay": bool(cache), "status": "failure"}
    with tempfile.TemporaryDirectory(dir=d) as folder:
        tmp = Path(folder)
        for name in ("case.json", "expanded.cir", "input.cir", "ng.npz", "fine.npz", "fine.json", "bias.json"):
            if (d / name).is_file():
                shutil.copyfile(d / name, tmp / name)
        if cache:
            if (cache / "ai" / "answer-1.json").is_file():
                cache = cache / "ai"
            for i in range(1, attempts + 1):
                for name in (f"answer-{i}.json", f"prompt-{i}.txt"):
                    if (cache / name).is_file():
                        shutil.copyfile(cache / name, tmp / name)
        try:
            row = evaluate(tmp, worker, "codex", model, "", attempts, replay=bool(cache), cancel=cancel)
            info.update(status=row["status"], attempts=row["attempt"], reason=row.get("reason", "")[:300])
            if "error" in row:
                info["worst_V"] = row["error"]["worst_V"]
            ok = row["status"] == "verified" and eligible(c, row)
            if row["status"] == "verified" and not ok:
                info["status"] = "incomplete"
            if cancel():
                raise InterruptedError("Stopped")
            if ok:
                for f in tmp.iterdir():
                    if f.name == "system.json" or f.name.startswith(("candidate.", "answer-", "prompt-", "trial-")):
                        f.replace(d / f.name)
                decision["chosen"] = "sol"
                decision["times_s"]["sol"] = [row["wall_s"]]
                return row
        finally:
            # Keep diagnostics for rejected candidates apart from the selected model.
            if decision["chosen"] != "sol":
                for f in tmp.iterdir():
                    if f.name.startswith(("answer-", "trial-", "prompt-")):
                        (d / "ai").mkdir(exist_ok=True)
                        f.replace(d / "ai" / f.name)


def finish(d, worker, result, notify, cancel, model=None, attempts=2, cache=None):
    """Local DAE → event engine → optional Sol → ngspice. Each pass requires the same evidence."""
    c = read(d / "case.json")
    decision = result["selection"]
    decision.setdefault("errors", {})
    decision.setdefault("times_s", {})
    if (decision["chosen"] != "ngspice" or c["negative"] or c["noise"] or not (d / "base.json").exists()
            or not read(d / "base.json").get("fine") or not (d / "expanded.cir").is_file()):
        return result
    from events import applicable, trial as event_trial

    if not (d / "native-system.json").is_file() and unforced(d, c):
        notify("Проверка нулевого равновесия без внешнего возбуждения")
        answer = dict(status="ok", reason="Unforced zero equilibrium", states=[], algebraic=[],
                      outputs=[dict(name=n, expr="0") for n in c["nodes"]])
        try:
            row = trial(d, worker, answer)
            if row["status"] == "verified" and eligible(c, row) and row["error"]["max_V"] < 1.e-12:
                decision["chosen"] = "equilibrium"
                decision["times_s"]["equilibrium"] = [row["wall_s"]]
                write(d / "answer-1.json", dict(provider="reduce", model="equilibrium", answer=answer, elapsed_s=0))
                result = dict(row, attempt=1, reason="Только нулевое равновесие без возбуждения.")
        except InterruptedError:
            raise
        except (ValueError, KeyError, ArithmeticError, RuntimeError) as exc:
            decision["errors"]["equilibrium"] = str(exc)[:240]
    if applicable(d, c):
        notify("Проверка событийной модели и моментов переключения")
        try:
            event = event_trial(d, c)
            write(d / "event-check.json", event)
            if event["status"] == "verified" and eligible(c, event):
                decision["chosen"] = "events"
                decision["times_s"]["events"] = [event["wall_s"]]
                result = event
            else:
                decision["errors"]["events"] = "Событийная модель не прошла проверку всех выходов."
        except InterruptedError:
            raise
        except Exception as exc:
            decision["errors"]["events"] = str(exc)[:240]

    if decision["chosen"] == "ngspice" and c["h"]:
        try:
            from dynamics import diagnose

            diagnosis = diagnose(d, c, result, cancel)
            if diagnosis:
                decision["statistics"] = diagnosis["status"]
                notify("Статистическая проверка · " + diagnosis["message"])
        except InterruptedError:
            raise
        except Exception as exc:
            decision["errors"]["dynamics"] = str(exc)[:240]
    if decision["chosen"] == "ngspice" and model:
        if cancel():
            raise InterruptedError("Stopped")
        notify("Локальная модель не прошла проверку. " + ("Кэш ответов" if cache else "Запрос к " + model))
        try:
            ai = try_ai(d, c, worker, model, attempts, cancel, cache, decision)
            if ai:
                result = ai
            else:
                decision["errors"]["ai"] = "ИИ не дал проверенной модели. Оставлен ngspice."
        except InterruptedError:
            raise
        except Exception as exc:
            decision["errors"]["ai"] = str(exc)[:260]
    result["selection"] = decision
    write(d / "result.json", result)
    return result
