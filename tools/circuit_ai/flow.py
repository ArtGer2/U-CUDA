"""Entry point for individual circuits and reusable test inventories."""

import argparse
import datetime
import getpass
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
        "step_h": str(c["h"] if native_copy else c["h"] / r.get("substeps", 1)),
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
    if (
        not c["noise"]
        and fine
        and r["status"] == "verified"
        and has_coverage(c, r.get("error", {}))
        and accepted(r["error"])
    ):
        model.update(
            route="optimized",
            answer=read(d / f"answer-{r['attempt']}.json")["answer"],
            substeps=r.get("substeps", 1),
        )
        if not c["h"]:
            model["frequencies"] = t.tolist()
        elif c["count"] * c["h"] < c["stop"] * (1 - 1e-13):
            model["include_stop"] = True
        copy = export(d)
    elif (
        not c["noise"]
        and fine
        and native_result
        and not native_result["delegated"]
        and has_coverage(c, native_result["error"])
        and accepted(native_result["error"])
    ):
        model.update(route="native")
        if not c["h"]:
            model["frequencies"] = t.tolist()
        if c["h"] and (d / "native-system.json").is_file():
            copy = export(d, native_copy=True)
    else:
        route = "ng"
        if fine and not c["noise"]:
            route = "fine-gear" if (d / "fine-method.json").is_file() else "fine"
        model.update(route=route)
        if c["h"]:
            model["grid"] = "adaptive"
    write(dest, model)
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
    if route == "optimized":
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
        if route == "native":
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
    stage("Раскрытие схемы в ngspice")
    expand(d, cache, notify)
    stage("Расчёт ngspice")
    try:
        reference(d, "ng")
    except RuntimeError as err:
        notify(str(err))
    if (d / "ng.json").exists():
        stage("Уточнённый расчёт ngspice")
        try:
            strict_reference(d, notify)
        except RuntimeError:
            notify("Уточнённый расчёт не сошёлся. Автоэкспорт отключён.")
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
    stage("Проверка сохранённой модели" if cache else "Вывод уравнений и проверка модели")
    if cache:
        for i in range(1, attempts + 1):
            f = cache / f"answer-{i}.json"
            if f.is_file():
                shutil.copyfile(f, d / f.name)
                prev = cache / f"prompt-{i}.txt"
                if prev.is_file():
                    shutil.copyfile(prev, d / prev.name)
    try:
        r = evaluate(d, worker, provider, model, key, attempts, replay=bool(cache), cancel=cancel)
    except InterruptedError:
        raise
    except Exception as err:
        if cache or not (d / "base.json").exists():
            raise
        r = {"status": "failure", "reason": str(err)[:300]}
        write(d / "result.json", r)
        notify(r["reason"])
    if (
        use_gpu
        and r.get("status") == "verified"
        and r.get("engine") != "expression"
        and r.get("variables")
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
        "--provider", choices=["codex", "openai", "anthropic", "claude", "ollama", *REDUCERS], default="codex"
    )
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--ask-token", action="store_true", help="Prompt for a local Ollama bearer token")
    parser.add_argument("--replay", type=Path, help="previous results, no model requests")
    parser.add_argument("--attempts", type=int, choices=[1, 2, 3], default=2)
    a = parser.parse_args()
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
    if any((out / n / "failure.json").exists() for n in names):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
