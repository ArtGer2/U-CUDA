"""Entry point for individual circuits and reusable test inventories."""

import argparse
import datetime
import getpass
import hashlib
import os
import re
import shutil

import numpy as np

from arithmetic import Model
from cases import HERE, Path, copy_case, inventory, prepare, read, write
from evaluate import (
    accepted,
    benchmark_native,
    evaluate,
    has_coverage,
    measurements,
    raw_trace,
    recover,
    reference_arrays,
)
from gpu import device_check
from jobs import command, native, reference, strict_reference
from providers import OLLAMA_DAE_MODEL, OLLAMA_MODEL, OLLAMA_PROVIDERS, REDUCERS, SOL


def executable():
    for path in (
        HERE.parent / "ucuda_circuit_worker.exe",
        HERE.parents[1] / "b/bin/Release/ucuda_circuit_worker.exe",
        HERE / "worker.exe",
    ):
        if path.is_file():
            return path
    raise FileNotFoundError("Build ucuda_circuit_worker (U_CUDA_CIRCUIT_AI=ON)")


def defaults():
    return Path.home() / "Desktop" / "U-CUDA-AI"


def result_dir(parent, name):
    clean = re.sub(r"[^A-Za-z0-9а-яА-ЯёЁ_.-]+", "_", name)[:64]
    folder = parent / (datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f-") + clean)
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def export(d, native_copy=False):
    # Only export a validated *transient* native model. Never overwrite a library system.
    c = read(d / "case.json")
    r = read(d / "result.json")
    checked = read(d / "base.json").get("native", {}) if native_copy else r
    if not has_coverage(c, checked.get("error", {})):
        return None
    if not c["h"] or (
        not native_copy
        and (r["status"] != "verified" or not r.get("variables") or r.get("engine") == "expression")
    ):
        return None
    if native_copy:
        a = {"model": "U-CUDA native"}
        system = read(d / "native-system.json")
        system["outputs"] = dict(system["nodes"])
    else:
        a = read(d / f"answer-{r['attempt']}.json")
        system = read(d / "system.json")
    safe_name = re.sub(r"[^A-Za-z0-9а-яА-ЯёЁ_.-]+", "_", c["name"])[:64]
    prefix = "Reduced " if a.get("provider") in REDUCERS else "AI "
    rec = {
        "name": ("Native " if native_copy else prefix) + safe_name,
        "kind": "dae",
        "mode": "Plain",
        "plain_text": system["equations"],
        "vars_text": system["vars"],
        "alg_text": system["alg"],
        "params_text": system.get("parameters", ""),
        "param_values": system.get("values", {}),
        "step_h": str(c["h"] / checked.get("substeps", 1)),
        "circuit_t_stop": str(c["stop"]),
        "init_conditions": {k: str(v) for k, v in system["initial"].items()},
        "note": "Circuit AI / "
        + a["model"]
        + " / "
        + c.get("scheme", "Rodas4")
        + " / fixed values\n"
        + "\n".join("V(" + k + ") = " + v for k, v in system["outputs"].items()),
    }
    dest = d / (safe_name + ".ucuda.json")
    write(dest, rec)
    return dest


ROUTES = {
    "statistical": "только статистика U-CUDA · поточечная точность не подтверждена",
    "events": "событийный расчёт CPU",
    "optimized": "проверенные формулы",
    "native": "уравнения U-CUDA",
    "ng": "ngspice",
    "fine": "уточнённый ngspice",
    "fine-gear": "ngspice Gear 2",
}


def finalize(d):
    """Select a runnable backend separately from the AI verdict. Never store output samples."""
    c = read(d / "case.json")
    r = read(d / "result.json")
    dest = d / "model.ucmodel"
    dest.unlink(missing_ok=True)
    alternative = d / "statistical.ucmodel"
    alternative.unlink(missing_ok=True)
    if c["negative"] or not (d / "base.json").exists():
        return None
    b = read(d / "base.json")
    native_result = b.get("native", {})
    t, ng, ref, fine = reference_arrays(d)
    if (
        not len(t)
        or not np.isfinite(t).all()
        or not np.isfinite(ng).all()
        or not np.isfinite(ref).all()
        or ng.shape != ref.shape
        or ng.shape != (len(t), len(c["nodes"]))
    ):
        raise ValueError("Incomplete model baseline")
    model = {"version": 1, "case": c, "samples": len(t)}
    copy = None
    choice = r.get("selection", {}).get("chosen")
    if (
        not c["noise"]
        and choice not in ("native", "ngspice", "none")
        and fine
        and r["status"] == "verified"
        and has_coverage(c, r.get("error", {}))
        and accepted(r["error"])
    ):
        model.update(
            route="events" if choice == "events" else "optimized",
            answer=read(d / "events.json") if choice == "events" else read(d / f"answer-{r['attempt']}.json")["answer"],
            substeps=r.get("substeps", 1),
        )
        if not c["h"]:
            model["frequencies"] = t.tolist()
        elif c["count"] * c["h"] < c["stop"] * (1 - 1e-13):
            model["include_stop"] = True
        if choice != "events":
            copy = export(d)
    elif (
        not c["noise"]
        and choice in (None, "native")
        and fine
        and native_result
        and not native_result["delegated"]
        and has_coverage(c, native_result["error"])
        and accepted(native_result["error"])
    ):
        model.update(route="native")
        if c.get("verify_native"):
            model["expanded_sha256"] = hashlib.sha256((d / "expanded.cir").read_bytes()).hexdigest()
        if not c["h"]:
            model["frequencies"] = t.tolist()
        if c["h"] and (d / "native-system.json").is_file():
            copy = export(d, native_copy=True)
    else:
        route = "ng"
        if fine and not c["noise"]:
            route = "fine-gear" if (d / "fine-method.json").is_file() else "fine"
        model.update(route=route)
        if route.startswith("fine") and read(d / "fine.json").get("adc_breakpoints"):
            model["adc_breakpoints"] = True
        if c["h"]:
            model["grid"] = "adaptive"
    write(dest, model)
    # Never substitute a statistical match for a verified time trace. The
    # optional file has its own route, label and evidence, no editor export.
    evidence = d / "statistics.json"
    if (choice == "ngspice" and fine and not c["noise"] and c.get("verify_native") and c["h"]
            and r["selection"].get("statistics") == "similar" and evidence.is_file()
            and native_result and not native_result.get("delegated")
            and has_coverage(c, native_result.get("error", {}))):
        stats = read(evidence)
        if (stats["status"] == "similar" and stats["source"] == "native" and stats["stop_s"] == c["stop"]
                and stats["step_s"] == c["h"] and stats["samples"] + stats["start_index"] == len(t)
                and stats["early"]["ok"] and stats["uncertainty"]["within"]
                and not stats["local"]["failed"] and not stats["baseline"]["failed"]):
            write(alternative, dict(
                version=1, case=c, samples=len(t), route="statistical",
                evidence_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest(),
                expanded_sha256=hashlib.sha256((d / "expanded.cir").read_bytes()).hexdigest(),
            ))
    return copy


def run_local(path, d, notify=print):
    """Recompute a saved model in a new directory. No provider, stored answers or reference traces required."""
    from waveforms import draw_signals

    data = read(path)
    c = data["case"]
    route = data["route"]
    count = data["samples"]
    if (
        data["version"] != 1
        or route not in ROUTES
        or c["negative"]
        or not 1 <= count <= 3000000
        or not 1 <= len(c["nodes"]) <= 512
    ):
        raise ValueError("Invalid local model")
    notify("Локальный расчёт · " + ROUTES[route])
    d.mkdir(exist_ok=True, parents=True)
    if any(d.iterdir()):
        raise ValueError("Use an empty output folder")
    if route == "events":
        from events import solve

        if not c["h"] or not count <= c["count"] <= 3000000:
            raise ValueError("Invalid event grid")
        t = np.arange(c["count"] - count + 1, c["count"] + 1) * c["h"]
        if data.get("include_stop"):
            t = np.r_[t[t >= c["start"] - c["h"] * 1e-7], c["stop"]]
            count = len(t)
        write(d / "case.json", c)
        y = solve(data["answer"], c, t)
    elif route == "optimized":
        if c["h"]:
            if not count <= c["count"] <= 3000000 or data["substeps"] not in (1, 2, 4, 8):
                raise ValueError("Invalid grid")
            t = np.arange(c["count"] - count + 1, c["count"] + 1) * c["h"]
            if data.get("include_stop"):
                t = np.r_[t[t >= c["start"] - c["h"] * 1e-7], c["stop"]]
                count = len(t)
        else:
            t = np.asarray(data["frequencies"], dtype=float)
        write(d / "case.json", c)
        m = Model(data["answer"], dict(c, substeps=data["substeps"]), d)
        if c["h"] and m.size and not m.assignments:
            command(d, "candidate", [executable(), "candidate"])
        y, _ = measurements(d, c, "candidate", t, m)
    else:
        if read(path.parent / "case.json") != c:
            raise ValueError("case.json changed, rebuild the model")
        copy_case(path.parent, d)
        if route in ("native", "statistical"):
            if route == "statistical":
                evidence = path.parent / "statistics.json"
                if (not c.get("verify_native") or not evidence.is_file()
                        or hashlib.sha256(evidence.read_bytes()).hexdigest() != data.get("evidence_sha256")):
                    raise ValueError("Нет исходной статистической проверки. Повторите расчёт.")
            if c.get("verify_native"):
                reference(d, "expand")
                if hashlib.sha256((d / "expanded.cir").read_bytes()).hexdigest() != data.get("expanded_sha256"):
                    raise ValueError("Исходная схема или библиотека изменилась. Повторите проверку.")
            command(d, "native", [executable(), "native"])
            t = (
                np.arange(c["count"] - count + 1, c["count"] + 1) * c["h"]
                if c["h"]
                else np.asarray(data["frequencies"])
            )
            y, meta = measurements(d, c, "native", t)
            if meta["delegated"]:
                raise ValueError("Native solver unavailable")
        else:
            if data.get("adc_breakpoints"):
                reference(d, "expand")
            reference(d, route)
            tag = "ng" if route == "ng" else "fine"
            if c["h"] and data.get("grid") == "adaptive":
                t, y = raw_trace(d, tag, c)
                count = len(t)
            else:
                with np.load(d / (tag + ".npz"), allow_pickle=False) as raw:
                    t, y = raw["t"], raw["y"]
    if (
        t.shape != (count,)
        or y.shape != (count, len(c["nodes"]))
        or not np.isfinite(t).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Incomplete model result")
    np.savez(d / "trace.npz", t=t, y=y)
    draw_signals(d, c, {ROUTES[route]: y}, t)
    notify(f"Готово · {count} отсчётов на каждый выход. Графики в signals.html, данные в trace.npz")
    return t, y


def expand(d, cache=None, notify=print):
    c = read(d / "case.json")
    if c.get("compat_export"):
        notify("Для экспорта использована копия библиотеки с круглыми скобками внутри выражений .model.")
    try:
        reference(d, "expand")
    except RuntimeError:
        if c.get("ps") or not c.get("source", "").lower().endswith(".kicad_sch") or cache:
            raise
        (d / "expand.log").replace(d / "first-expand.log")
        notify("KiCad · повтор раскрытия в режиме PSpice")
        write(d / "case.json", dict(c, ps=True))
        reference(d, "expand")
    deck = (d / "expanded.cir").read_text(encoding="utf8")
    want_bias = (
        not read(d / "case.json")["h"] or re.search(r"(?im)^\s*[qdjm]\S+\s", deck)
    ) and not re.search(r"(?im)^\s*\.tran.*\buic\b", deck)
    if cache:
        want_bias = (cache / "bias.json").is_file()
    if want_bias:
        try:
            reference(d, "bias")
        except RuntimeError as err:
            notify("Рабочая точка недоступна · " + str(err)[:180])


def process(
    d, provider, model, key="", attempts=2, use_gpu=False, cache=None, notify=print, cancel=lambda: False
):
    def stage(text):
        if cancel():
            raise InterruptedError("Stopped")
        notify(text)

    worker = executable()
    automatic = provider in ("auto", "hybrid")
    c = read(d / "case.json")
    if provider == "auto" and cache:
        raise ValueError("Для автоматического режима не требуется кэш ответов ИИ.")
    # A previous verification may have selected a finer native step. Start
    # every new comparison on the original grid, including provider runs.
    if automatic or c.get("verify_native"):
        c.pop("verify_native", None)
        c.pop("native_substeps", None)
        if automatic:
            c["verify_native"] = True
        write(d / "case.json", c)
    stage("Раскрытие схемы в ngspice")
    try:
        expand(d, cache, notify)
    except RuntimeError as err:
        if not automatic:
            raise
        notify("Не удалось раскрыть подсхемы. Запуск исходного списка цепей. " + str(err)[:160])
    stage("Расчёт ngspice")
    try:
        reference(d, "ng")
    except RuntimeError as err:
        notify(str(err))
    deterministic = not automatic or not (c["noise"] or c["negative"])
    can_verify = deterministic and (not automatic or (d / "expanded.cir").is_file())
    derived = True
    if automatic and can_verify and (d / "ng.json").exists():
        stage("Построение ДАУ без подмены решателя")
        try:
            command(d, "derive", [worker, "derive"])
        except RuntimeError as err:
            from events import applicable
            from automatic import unforced

            derived = False
            can_verify = provider == "hybrid" or applicable(d, c) or unforced(d, c)
            notify("Исходная ДАУ недоступна. " + str(err)[:250])
    if (d / "ng.json").exists() and can_verify:
        stage("Уточнённый расчёт ngspice")
        try:
            strict_reference(d, notify)
        except RuntimeError:
            notify("Уточнённый расчёт не сошёлся. Автоэкспорт отключён.")
    if not automatic or (derived and can_verify and (d / "fine.json").is_file()):
        stage("Исходные уравнения U-CUDA")
        try:
            native(d, worker)
        except RuntimeError as e:
            notify(str(e))
    if (d / "ng.json").exists():
        try:
            recover(d, worker)
        except RuntimeError as err:
            notify(str(err))
            benchmark_native(d)
    if provider == "reduce":
        attempts = 1
    stage("Локальная проверка" if automatic else "Проверка сохранённой модели" if cache
          else "Вывод уравнений и проверка модели")
    if cache and not automatic:
        for i in range(1, attempts + 1):
            f = cache / f"answer-{i}.json"
            if f.is_file():
                shutil.copyfile(f, d / f.name)
                prev = cache / f"prompt-{i}.txt"
                if prev.is_file():
                    shutil.copyfile(prev, d / prev.name)
    try:
        if automatic:
            from automatic import local_check

            r = local_check(d, worker, stage, cancel)
        else:
            r = evaluate(d, worker, provider, model, key, attempts, replay=bool(cache), cancel=cancel)
    except InterruptedError:
        raise
    except Exception as err:
        if cache or not (d / "base.json").exists():
            raise
        r = {"status": "failure", "reason": str(err)[:300]}
        if automatic:
            r["selection"] = {"chosen": "ngspice"}
        write(d / "result.json", r)
        notify(r["reason"])
    if automatic:
        from automatic import finish

        r = finish(d, worker, r, stage, cancel, model if provider == "hybrid" else None, attempts, cache)
    if (
        use_gpu
        and ((r.get("status") == "verified" and r.get("engine") != "expression" and r.get("variables"))
             or r.get("selection", {}).get("chosen") == "native")
        and read(d / "case.json")["h"]
    ):
        for mode in ("candidate", "native"):
            if not (d / (mode + ".bin")).is_file() or read(d / (mode + ".json")).get("delegated"):
                continue
            stage("Проверка CUDA · " + mode)
            try:
                device_check(d, worker, mode)
            except Exception as e:  # noqa: BLE001 - record failure and continue the independent run
                notify(str(e)[:320])
    stage("Подготовка отчёта")
    target = finalize(d)
    if (d / "model.ucmodel").exists():
        notify("model.ucmodel · " + ROUTES[read(d / "model.ucmodel")["route"]])
    if target:
        notify("Копия для импорта в U-CUDA: " + str(target.name))
    return r


def setup_env():
    if "CUDA_PATH" in os.environ:
        cuda = Path(os.environ["CUDA_PATH"]) / "bin"
        os.environ["PATH"] = os.pathsep.join([str(cuda / "x64"), str(cuda), os.environ["PATH"]])
    for name in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "CODEX_API_KEY",
        "CLAUDE_CODE_OAUTH_TOKEN",
    ):
        os.environ.pop(name, None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="KiCad, netlist or a prepared suite directory")
    parser.add_argument("--nodes", nargs="+")
    parser.add_argument("--analysis", default="")
    parser.add_argument("--pspice", action="store_true")
    parser.add_argument("--out", type=Path, default=defaults())
    parser.add_argument("--model")
    parser.add_argument(
        "--provider", choices=["auto", "hybrid", "codex", "openai", "anthropic", "claude", "ollama", *REDUCERS]
    )
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--ask-token", action="store_true", help="Prompt for a local Ollama bearer token")
    parser.add_argument("--replay", type=Path, help="previous results, no model requests")
    parser.add_argument("--attempts", type=int, choices=[1, 2, 3], default=2)
    a = parser.parse_args()
    if not a.provider:
        a.provider = "codex" if a.replay else "auto"
    if a.provider == "auto" and a.replay:
        parser.error("--replay is for saved provider answers. Run --provider auto without --replay.")
    setup_env()
    if not a.source.exists():
        parser.error("Invalid input path")
    if a.source.suffix.lower() == ".ucmodel":
        out = result_dir(a.out.resolve(), a.source.parent.name)
        run_local(a.source.resolve(), out)
        print(out / "signals.html")
        return
    if not a.model:
        if a.provider in ("openai", "anthropic"):
            parser.error("Specify --model")
        a.model = {
            "auto": "local",
            "hybrid": SOL,
            "codex": SOL,
            "ollama": OLLAMA_MODEL,
            "ollama-dae": OLLAMA_DAE_MODEL,
            "reduce": "native-order",
            "claude": "sonnet",
        }[a.provider]
    if a.ask_token and a.provider not in OLLAMA_PROVIDERS:
        parser.error("--ask-token requires --provider ollama or ollama-dae")
    key = ""
    if not a.replay:
        if a.ask_token:
            key = getpass.getpass("Ollama token: ").strip()
        elif a.provider in ("openai", "anthropic"):
            key = getpass.getpass("API key: ")
    src = a.source.resolve()
    out = result_dir(a.out.resolve(), src.stem)
    names, batch = inventory(src)
    write(out / "suite.json", names)
    from report import render

    for name in names:
        d = out / name
        d.mkdir()
        try:
            if batch:
                copy_case(batch / name, d)
            else:
                prepare(d, src, a.nodes, ps=a.pspice, analysis=a.analysis)
            cache = (
                (a.replay / name if batch or (a.replay / name).is_dir() else a.replay) if a.replay else None
            )
            process(d, a.provider, a.model, key, a.attempts, a.gpu, cache)
        except Exception as e:  # noqa: BLE001 - record failure and continue the independent run
            write(d / "failure.json", {"reason": str(e)[:400]})
            print(name, "failed", str(e)[:400])
    render(out)
    print(out / "Report.html")
    if any(
        (out / n / "failure.json").exists()
        or (a.provider in ("auto", "hybrid") and not (out / n / "model.ucmodel").exists())
        for n in names
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
