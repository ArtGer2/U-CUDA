"""Report only measured outcomes. One record per input, including rejected inputs."""

import csv
import html
import statistics
import sys
from collections import Counter

from cases import Path, read, write
from evaluate import accepted, has_coverage

STATUS = {
    "verified": "В допуске",
    "drift": "Расхождение на интервале",
    "rejected": "Отклонено",
    "stochastic": "Случайный сигнал",
    "invalid input": "Некорректный вход",
    "single reference": "Нет уточнения",
    "legacy grid": "Нужна повторная проверка",
    "unsupported": "Модель не выведена",
    "no reference": "Нет расчёта ngspice",
    "failure": "Ошибка запуска",
}


def optional(p):
    return read(p) if p.is_file() else {}


def group(d):
    c = optional(d / "case.json")
    b = optional(d / "base.json")
    a = optional(d / "result.json")
    why = optional(d / "failure.json").get("reason", "")
    ng = b.get("ng", optional(d / "ng.json"))
    nat = b.get("native", {})
    prompts = sorted(d.glob("answer-*.json"))
    responses = [read(p) for p in prompts[: a.get("attempt", len(prompts))]]
    route = optional(d / "model.ucmodel").get("route", "")
    status = a.get("status", "failure")
    if not ng and not why and not c.get("negative"):
        status = "no reference"
    err = a.get("error", {})
    if status == "verified" and not has_coverage(c, err):
        status = "legacy grid"

    def val(m, metric="worst_V"):
        return m.get("error", {}).get(metric)

    def div(num, den):
        return num / den if num is not None and den and den > 0 else None

    good = status == "verified"
    alt = optional(d / "rodas4.metrics.json") or optional(d / "rodas4.time.json")
    cats = [optional(d / (n + "_gpu.metrics.json")) for n in ("native", "candidate")]
    gpu_ok = [bool(m.get("error")) and has_coverage(c, m["error"]) and accepted(m["error"]) for m in cats]
    reasons = [x for x in [why, a.get("reason"), a.get("retry_error"), b.get("native_error")] if x]
    selection = a.get("selection", {})
    ai = selection.get("ai", {})
    if ai and selection.get("chosen") != "sol":
        responses = [read(p) for p in sorted((d / "ai").glob("answer-*.json"))[:ai.get("attempts", 0)]]
    if ai.get("replay"):
        reasons.append("Ответ ИИ из кэша проверен повторно. Время генерации относится к исходному запросу.")
    dyn = optional(d / "dynamics.json").get("local", {})
    stat = optional(d / "statistics.json")
    if stat and stat["status"] != "not_applicable":
        reasons.insert(0, stat["message"] + " " + stat["reason"])
    if dyn:
        reasons.append(
            "Диагностика локальной модели. Спектр TV " + num(dyn["spectrum_tv"])
            + ", распределение W₁/σ " + num(dyn["wasserstein_sigma"])
            + ", фазовый портрет TV " + num(dyn["portrait_tv"]) + ". Это не проверка траектории."
        )
    if selection:
        timings = " · ".join(
            f"{k} {statistics.median(samples)*1000:.2f} мс ({len(samples)})"
            for k, samples in selection.get("times_s", {}).items()
        )
        reasons.insert(0, "Автовыбор — " + selection["chosen"] + ". " + timings)
        reasons.extend(selection.get("errors", {}).values())
    if status == "legacy grid":
        reasons.append("Старое сравнение пропускает точки между отсчётами. Запустите проверку заново.")
    measured = nat if selection.get("chosen") == "native" else a
    observed = measured.get("error", {})
    if observed.get("coverage"):
        span = observed["coverage"]
        reasons.append(f"Проверено {observed['samples']} точек от {span['start']:.6g} до {span['stop']:.6g} с.")
    for label, metrics, checked in zip(("U-CUDA", "Кандидат"), cats, gpu_ok):
        if metrics and not checked:
            reasons.append(f"{label} CUDA · точность не подтверждена, время исключено из сводки ускорения.")
    for engine in ("native", "candidate"):
        log = d / (engine + "_gpu.log")
        if log.is_file() and "out of memory" in log.read_text(encoding="utf8", errors="replace").lower():
            reasons.append(engine + " CUDA · недостаточно памяти.")
    if (d / "ram-limit.json").exists():
        reasons.append("Сборка исходной модели CUDA остановлена из-за нехватки оперативной памяти.")
    if (d / "fine.time.json").exists() and read(d / "fine.time.json").get("exit") == 124:
        reasons.append("Уточнённый расчёт ngspice превысил лимит времени.")
    if (
        not ng
        and (d / "ng.log").is_file()
        and "Timestep too small" in (d / "ng.log").read_text(encoding="utf8", errors="replace")
    ):
        reasons.append("ngspice остановился на первом шаге. Шаг слишком мал.")
    if c.get("h") and not b.get("fine") and ng:
        reasons.append("Уточнённая траектория отсутствует. Сравнение с обычным ngspice.")
    for prefix in ("native", "candidate"):
        gpu = optional(d / (prefix + "_gpu.time.json"))
        if gpu.get("exit"):
            reasons.append(
                prefix
                + " CUDA · "
                + (
                    "превышено время"
                    if gpu["exit"] == 124
                    else "более 64 переменных"
                    if gpu["exit"] == 125
                    else "ошибка расчёта"
                )
            )
    if (d / "fine-method.json").exists():
        reasons.append("Уточнённая траектория рассчитана методом Gear 2.")
    if c.get("compat_export"):
        reasons.append("KiCad использовал копию библиотеки с нормализацией скобок в .model.")
    if alt:
        reasons.append("После неустойчивого Rodas4 использован Radau5.")
    if not ng:
        reasons.append("Нет законченной траектории ngspice.")
    if status in ("drift", "rejected") and err.get("channels"):
        worst = max(err["channels"], key=lambda x: x["rmse_V"])
        reasons.append(
            f"Худший выход V({worst['node']}). RMSE {num(worst['rmse_V'])} В, максимум {num(worst['max_V'])} В."
        )
    if (d / "inference-timeout.json").exists():
        reasons.append("Первый запрос превысил лимит времени. Ответ получен при повторном обращении.")
    if c.get("noise"):
        reasons.append("Для независимых реализаций шума поточечная проверка не применяется.")
    native_s = nat.get("solve_s")
    row = {
        "case": d.name,
        "status": status,
        "route": route,
        "auto_choice": selection.get("chosen", ""),
        "ai_check": ai.get("status", ""),
        "ai_replay": ai.get("replay", ""),
        "similar_dynamics": dyn.get("similar", ""),
        "statistical_status": stat.get("status", ""),
        "statistical_model": (d / "statistical.ucmodel").is_file(),
        "checked_ucuda": bool(b.get("fine")) and route in ("native", "optimized", "events") and (
            good and accepted(err) if route != "native" else not nat.get("delegated")
            and bool(nat.get("error")) and has_coverage(c, nat["error"]) and accepted(nat["error"])
        ),
        "substeps": measured.get("substeps"),
        "method": "Events CPU" if route == "events" else c.get("scheme", "Rodas4") if c.get("h") else "AC",
        "channels": len(c.get("nodes", [])),
        "samples": observed.get("samples", ng.get("samples")),
        "stop_s": c.get("stop"),
        "reference": "ngspice fine" if b.get("fine") else "ngspice" if ng else "-",
        "provider": responses[-1]["provider"] if responses else "",
        "model": responses[-1]["model"] if responses else "",
        "attempts": len(responses),
        "inference_s": sum(r["elapsed_s"] for r in responses),
        "native_backend": nat.get("engine", ""),
        "native_vars": nat.get("variables"),
        "ai_backend": a.get("engine", ""),
        "ai_vars": a.get("variables"),
        "ng_rmse_V": val(ng),
        "native_rmse_V": val(nat),
        "ai_rmse_V": val(a),
        "ai_peak_error_V": val(a, "max_V"),
        "ai_first5_rmse_V": val(a, "first5_V"),
        "ai_vs_ng_V": a.get("vs_ng", {}).get("worst_V"),
        "ai_vs_native_V": a.get("vs_native", {}).get("worst_V"),
        "ng_s": ng.get("solve_s"),
        "native_s": native_s,
        "ai_s": a.get("solve_s"),
        "ng_wall_s": b.get("ng_wall"),
        "native_wall_s": nat.get("wall_s"),
        "ai_wall_s": a.get("wall_s"),
        "native_compile_s": nat.get("compile_s"),
        "ai_compile_s": a.get("compile_s"),
        "speedup_vs_ng": div(ng.get("solve_s"), a.get("solve_s")) if good else None,
        "speedup_vs_native": div(native_s, a.get("solve_s")) if good and not nat.get("delegated") else None,
        "native_gpu_s": cats[0].get("solve_s"),
        "ai_gpu_s": cats[1].get("solve_s"),
        "native_gpu_rmse_V": val(cats[0]),
        "ai_gpu_rmse_V": val(cats[1]),
        "ai_gpu_vs_cpu_V": cats[1].get("vs_cpu", {}).get("worst_V"),
        "export": next((x.name for x in d.glob("*.ucuda.json")), "") if good or route == "native" else "",
        "diagnostics": " ".join(reasons)[:750],
        "gpu_pair_verified": all(gpu_ok),
    }
    channels = []
    method = "AI" if not selection or selection.get("chosen") == "sol" else (
        "events" if route == "events" else "reduced"
    )
    for title, m in [
        ("ngspice", ng),
        ("native", nat),
        (method, a),
        ("native GPU", cats[0]),
        (method + " GPU", cats[1]),
    ]:
        for chan in m.get("error", {}).get("channels", []):
            channels.append(dict(case=d.name, method=title, **chan))
    if ai and selection.get("chosen") != "sol":
        trial = optional(d / "ai" / f"trial-{ai.get('attempts', 0)}.json")
        for chan in trial.get("error", {}).get("channels", []):
            channels.append(dict(case=d.name, method="AI rejected", **chan))
    return row, channels


def csv_file(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        if not rows:
            return
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: (
                        "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "@", "+", "-")) else v
                    )
                    for k, v in row.items()
                }
            )


def esc(s):
    return html.escape(str(s))


def num(x):
    return "—" if x is None else f"{x:.4g}".replace(".", ",")


def summarize(rows):
    summary = {
        "cases": len(rows),
        "routes": dict(Counter(r.get("route") or "none" for r in rows)),
        "statuses": dict(Counter("verified" if r["auto_choice"] and r["checked_ucuda"] else r["status"] for r in rows)),
        "candidate_statuses": dict(Counter(r["status"] for r in rows)),
        "chosen": dict(Counter(r["auto_choice"] for r in rows if r["auto_choice"])),
        "fallback_ai_checks": sum(bool(r["ai_check"]) for r in rows),
        "fallback_ai_accepted": sum(r["auto_choice"] == "sol" and r["checked_ucuda"] for r in rows),
        "diagnostics": sum(r["similar_dynamics"] != "" for r in rows),
        "statistical_verdicts": dict(Counter(r["statistical_status"] for r in rows if r["statistical_status"])),
        "statistical_models": sum(r["statistical_model"] for r in rows),
        "checked_ucuda": sum(r["checked_ucuda"] for r in rows),
        "control": sum(r["reference"] == "ngspice fine" for r in rows),
        "exports": sum(bool(r["export"]) for r in rows),
        "native_completed": sum(r["native_s"] is not None for r in rows),
        "delegated": sum("->" in r["native_backend"] for r in rows),
        "ng_completed": sum(r["ng_s"] is not None for r in rows),
        "ai_completed": sum(r["ai_s"] is not None for r in rows),
        "gpu_pairs": sum(r["ai_gpu_s"] is not None and r["native_gpu_s"] is not None for r in rows),
    }
    verified = [r for r in rows if r["status"] == "verified"]
    gpu = [r for r in verified if r["gpu_pair_verified"] and r["ai_gpu_s"] and r["native_gpu_s"]]
    if gpu:
        ratios = [r["native_gpu_s"] / r["ai_gpu_s"] for r in gpu]
        summary["gpu_verified"] = {
            "pairs": len(gpu),
            "faster": sum(x > 1 for x in ratios),
            "median_ratio": statistics.median(ratios),
        }
    if verified and not all(r["auto_choice"] for r in verified):
        summary["median_generation_s"] = statistics.median(r["inference_s"] for r in verified)
    for k in ("ng", "native"):
        matched = [r for r in rows if r["speedup_vs_" + k] is not None]
        speed = [r["speedup_vs_" + k] for r in matched]
        wall = [
            r[k + "_wall_s"] / r["ai_wall_s"]
            for r in matched
            if r.get(k + "_wall_s") and r.get("ai_wall_s")
        ]
        summary[k + "_wall"] = {
            "count": len(wall),
            "faster": sum(v > 1 for v in wall),
            "median_speed": statistics.median(wall) if wall else None,
        }
        summary[k + "_verified"] = {
            "count": len(speed),
            "faster": sum(v > 1 for v in speed),
            "median_speed": statistics.median(speed) if speed else None,
        }
    return summary


def render(out):
    rows = []
    channels = []
    dynamics = []
    statistics_rows = []
    for name in read(out / "suite.json"):
        d = out / name
        st = optional(d / "statistics.json")
        if st and st["status"] != "not_applicable":
            ci = st.get("uncertainty") or {}
            for kind in ("local", "baseline"):
                check = st.get(kind, {})
                statistics_rows.append(dict(
                    case=name, source=st["source"] if kind == "local" else "ng",
                    verdict=st["status"] if kind == "local" else "control",
                    first5=st.get("early", {}).get("ok") if kind == "local" else None,
                    samples=st.get("samples"), blocks=ci.get("blocks"),
                    mean_upper=ci.get("mean_upper") if kind == "local" else None,
                    std_upper=ci.get("std_upper") if kind == "local" else None,
                    **{k: check.get("metrics", {}).get(k) for k in st["limits"]},
                    failed=" ".join(check.get("failed", [])), reason=st["reason"] if kind == "local" else "",
                ))
        data = optional(d / "dynamics.json")
        if data:
            for key in ("local", "ng"):
                stats = data[key]
                dynamics.append(dict(
                    case=name, source=data["source"] if key == "local" else "ng", samples=data["samples"],
                    first5=stats["short"], similar=stats["similar"], spectrum_tv=stats["spectrum_tv"],
                    wasserstein_sigma=stats["wasserstein_sigma"], portrait_tv=stats["portrait_tv"],
                    axes=" ".join(stats["axes"]), slope_per_s=(stats["divergence"] or {}).get("slope_per_s"),
                    fine_slope_per_s=(stats["reference_divergence"] or {}).get("slope_per_s"),
                ))
        if (
            not (d / "signals.html").exists()
            and ((d / "model.ucmodel").is_file() or optional(d / "result.json").get("error"))
            and (d / "ng.npz").is_file()
        ):
            try:
                from waveforms import plot

                plot(d)
            except (ValueError, RuntimeError, ArithmeticError, KeyError, OSError) as exc:
                print(name, "graph:", str(exc)[:180])
        r, ch = group(d)
        rows.append(r)
        channels.extend(ch)
    summary = summarize(rows)
    trials = optional(out / "timings/stats.json")
    if trials:
        summary["repetitions"] = trials
    write(out / "summary.json", summary)
    csv_file(out / "comparison.csv", rows)
    csv_file(out / "channels.csv", channels)
    if dynamics:
        csv_file(out / "dynamics.csv", dynamics)
    if statistics_rows:
        csv_file(out / "statistics.csv", statistics_rows)

    def link(d, p, title):
        from urllib.parse import quote

        return f'<a href="{quote(d.name)}/{quote(p)}">{esc(title)}</a>' if (d / p).is_file() else ""

    from flow import ROUTES

    body = []
    displayed = Counter()
    for r in rows:
        d = out / r["case"]
        ok = r["checked_ucuda"] if r["auto_choice"] else r["status"] == "verified"
        status = "verified" if ok else r["status"]
        displayed[status] += 1
        clr = "green" if ok else "amber" if r["status"] == "drift" else "dark"
        cells = [
            esc(r["case"]),
            "Проверена исходная ДАУ" if ok and r["auto_choice"] == "native" else esc(STATUS[r["status"]]),
            esc(ROUTES.get(r["route"], "—")),
            esc(r["method"]),
            esc(r["samples"] or "—"),
            num(r["native_vars"]) + " → " + num(r["ai_vars"]),
        ] + [
            num(r[k])
            for k in ["ng_rmse_V", "native_rmse_V", "ai_rmse_V", "ng_s", "native_s", "ai_s", "ai_gpu_s"]
        ]
        links = " ".join(
            [
                link(d, "model.ucmodel", "Запуск без ИИ"),
                link(d, "signals.html", "Графики"),
                link(d, "input.cir", "Схема"),
                link(d, "expanded.cir", "Раскрытие"),
                link(d, "system.json", "Проверяемые уравнения"),
                link(d, "native-system.json", "Уравнения U-CUDA"),
                link(d, "result.json", "Проверка"),
                link(d, "base.json", "Исходная модель"),
                link(d, "event-check.json", "Переключения"),
                link(d, "dynamics.json", "Динамика"),
                link(d, "statistics.json", "Статистическая проверка"),
                link(d, "statistical.ucmodel", "Модель только для статистики"),
                link(d, "ai/trial-1.json", "Проверка ИИ"),
                link(d, "native_gpu.metrics.json", "U-CUDA GPU"),
                link(d, "candidate_gpu.metrics.json", "Кандидат GPU"),
                link(d, "prompt-1.txt", "Запрос"),
            ]
            + [link(d, p.name, p.stem) for p in sorted(d.glob("answer-*.json"))]
            + [link(d, p.name, "Подстановки " + p.stem.split("-")[-1]) for p in sorted(d.glob("order-*.json"))]
        )
        if r["export"]:
            links += " " + link(d, r["export"], "Файл для U-CUDA")
        row = (
            "<tr><th>"
            + cells[0]
            + "</th>"
            + "".join("<td>" + str(s) + "</td>" for s in cells[1:])
            + "</tr>"
        )
        sub = f"{esc(r['native_backend'])} · {esc(r['ai_backend'])} · {esc(r['model'])} · Попыток {r['attempts']} · Генерация {num(r['inference_s'])} с · Опора {esc(r['reference'])}"
        if (r["substeps"] or 1) > 1:
            sub += f" · Внутренних шагов {r['substeps']}"
        if r["diagnostics"]:
            sub += "<br>" + esc(r["diagnostics"])
        attempts = optional(d / "result.json").get("history", [])
        if len(attempts) > 1:
            sub += "<br>" + " → ".join(esc(STATUS[x]) for x in attempts)
        body.append(
            f'<tbody class="{clr}" data-status="{esc(status)}" data-case="{esc(d.name.lower())}">'
            + row
            + '<tr><td class="detail" colspan="14">'
            + sub
            + "<br>"
            + links
            + "</td></tr></tbody>"
        )
    options = "".join(
        f'<option value="{k}">{STATUS[k]} ({v})</option>' for k, v in displayed.items()
    )
    speed = summary["native_verified"]
    vs = summary["ng_verified"]
    page = PAGE.replace("@@OPTIONS@@", options).replace("@@ROWS@@", "".join(body))
    page = page.replace("@@DYNAMICS@@", '<a href="dynamics.csv">Динамика CSV</a>' if dynamics else "")
    page = page.replace("@@STATISTICS@@", (
        f'<p><a href="statistics.csv">Статистическая проверка CSV</a> · '
        f'Доступно моделей только для статистики — {summary["statistical_models"]}. '
        'В число точных траекторий они не входят. Для поточечного расчёта оставлен ngspice.</p>'
    ) if statistics_rows else "")
    for k, v in {
        "n": len(rows),
        "pass_n": sum(r["checked_ucuda"] if r["auto_choice"] else r["status"] == "verified" for r in rows),
        "exports": summary["exports"],
        "control": summary["control"],
        "native_models": summary["routes"].get("native", 0),
        "spice_models": sum(summary["routes"].get(k, 0) for k in ("ng", "fine", "fine-gear")),
        "gpu": summary["gpu_pairs"],
        "faster": speed["faster"],
        "pairs": speed["count"],
        "faster_ng": vs["faster"],
        "pairs_ng": vs["count"],
        "delegated": summary["delegated"],
    }.items():
        page = page.replace("@@" + k + "@@", str(v))
    repeats = ""
    if trials:

        def line(key):
            x = trials[key]
            return f"{x['faster']} из {x.get('pairs', trials['cases'])} &nbsp;·&nbsp; {num(x['median_ratio'])}×"

        repeats = f"""<section><h2>Повторные замеры без вызова модели</h2>
<p>Для каждого режима в допуске выполнено {trials["repeats"]} последовательных прогона. В каждой ячейке указано, в скольких случаях модель быстрее, затем медиана отношения времени исходного метода ко времени модели. Меньше 1 означает замедление.</p>
<div class="scroll"><table><thead><tr><th>С чем сравниваем</th><th>Расчёт</th><th>С запуском и компиляцией</th></tr></thead>
<tbody><tr><th>ngspice</th><td>{line("ng")}</td><td>{line("ng_wall")}</td></tr>
<tr><th>Обычная U-CUDA</th><td>{line("native")}</td><td>{line("native_wall")}</td></tr></tbody></table></div>
<p>Сбой повторов — {trials["failures"]}. Таблица всех режимов ниже показывает первый эксперимент. При повторах используются те же ответы и контрольные трассы.</p>
<a href="timings/medians.csv">Медианы по схемам</a><a href="timings/runs.csv">Все повторы</a></section>"""
    if "gpu_verified" in summary:
        g = summary["gpu_verified"]
        repeats += f"""<section><b>Одна траектория на видеокарте</b><p>Среди прошедших проверку на CPU моделей есть {g["pairs"]} пар замеров на GPU. Оптимизированная модель быстрее штатной на GPU в {g["faster"]} случаях. Медиана отношения времён — {num(g["median_ratio"])}×. У каждого варианта один замер. Сверка GPU и CPU приведена в CSV.</p></section>"""
    if "median_generation_s" in summary:
        repeats += f"""<p>Медиана времени генерации на принятых моделях — {num(summary["median_generation_s"])} с. Этот однократный расход не входит в ускорение.</p>"""
    page = page.replace("@@REPETITIONS@@", repeats)
    (out / "Report.html").write_text(page, encoding="utf8")
    return summary


PAGE = """<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Проверка моделей · U-CUDA</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f4;color:#142e38;font:16px/1.53 Segoe UI,sans-serif;font-variant-numeric:tabular-nums}main{max-width:1530px;margin:auto;padding:28px 3%}
header{background:#143445;color:#fff;padding:22px 30px;border-radius:16px}h1{font-size:clamp(23px,3vw,40px);margin:0 0 16px}
.stats{display:flex;flex-wrap:wrap;gap:14px 45px}.stats b{font-size:30px;color:#7ce6bc;display:block}.stats div{font-size:14px}
section{margin:22px 0}table{width:100%;border-spacing:0;border-collapse:collapse;font-size:14px;background:white}
th,td{text-align:right;white-space:nowrap;padding:10px 8px}th:first-child,td:nth-child(2){text-align:left}thead{background:#dbe7e6}
.detail{white-space:normal;text-align:left;overflow-wrap:anywhere;max-width:900px;color:#425969;font-size:13px;border-bottom:1px solid #d5dfdd;padding:0 12px 12px}a{color:#00655f;font-weight:600;margin-right:12px}
.scroll{overflow:auto;border-radius:10px}.green td:nth-child(2){color:#087454;font-weight:600}.amber td:nth-child(2){color:#ad520e}.dark td:nth-child(2){color:#954035}tbody:hover{background:#f3fafa}
.controls{display:flex;gap:12px;flex-wrap:wrap;margin:20px 0 12px;align-items:center}input,select{color:inherit;border:1px solid #abc0c5;background:white;padding:9px 14px;font:inherit;border-radius:6px;max-width:100%}summary{cursor:pointer}p{max-width:1150px}code{font-size:14px}
</style></head><body><main>
<header><h1>U-CUDA · проверка моделей схем</h1><div class="stats">
<div><b>@@n@@</b>Тестовых режимов</div><div><b>@@pass_n@@</b>Моделей в допуске</div><div><b>@@exports@@</b>Копий для импорта</div><div><b>@@control@@</b>Уточнённых расчётов</div><div><b>@@gpu@@</b>Пар на CUDA</div></div></header>
<p>Для автопроверки учитывается выбранная модель U-CUDA. Колонки «Модель» и замеры ускорения относятся к проверяемому сокращению, даже когда исходная ДАУ оказалась быстрее. Время подготовки и проверки схемы в ускорение не входит.</p>
@@STATISTICS@@<section><b>Первый прогон моделей в допуске</b>
<p>По времени расчёта оптимизированная версия обошла исходную U-CUDA в @@faster@@ из @@pairs@@ сравнений и ngspice в @@faster_ng@@ из @@pairs_ng@@. Сюда входят прямые выражения и частотные модели. Передачу расчёта из U-CUDA в ngspice (@@delegated@@) исключили из сравнения с собственным решателем. Одна строка соответствует одному набору параметров.</p>
<details><summary>Как читать результаты и где граница допуска</summary>
<p>Дополнительно сохранено исходных моделей U-CUDA в допуске — @@native_models@@. Для @@spice_models@@ режимов оставлен прямой запуск ngspice. Он не засчитывается как успешный вывод уравнений. Для повтора откройте model.ucmodel в панели Circuit AI. Для обычной U-CUDA и ngspice сохраните рядом исходные case.json и input.cir, а также доступ к библиотекам.</p>
<p>В первых трёх числовых колонках после размера системы приведена максимальная по наблюдаемым каналам RMSE в вольтах по всем отсчётам. Для частотного анализа берётся модуль комплексной разности. По возможности использован ngspice с ограничением шага в пять раз меньше и допуском reltol 10⁻⁷. Если этот прогон не завершён, разница посчитана с обычным ngspice. Уточнённая модель остаётся численным приближением.</p>
<p>Каждый выход должен пройти проверку по первым 5% отсчётов (RMSE ≤ 20 мкВ + 0,1% пикового значения опорного сигнала), по всему интервалу (RMSE ≤ 0,1 мВ + 1%) и по пику ошибки (≤ 1 мВ + 5%). «Расхождение на интервале» означает, что короткая проверка пройдена, но сигнал позже вышел за пределы. В хаотических режимах это возможно и при верных уравнениях. Допустимое отклонение среднеквадратичного уровня составляет 10 мВ + 10% пика. Уравнения за пределами допуска не экспортируются. Проверка относится к конкретным значениям параметров, длительности и выбранным выходам.</p>
<p>Время расчёта в секундах. Для ngspice включены загрузка схемы и run, для U-CUDA — численный цикл с получением каналов. Для прямых выражений и AC учитывается вычисление в NumPy. Компиляция, вызовы модели и полное время с запуском вынесены в CSV. В колонке CUDA показан отдельный запуск одной траектории, если он завершён. Это не пакет из 10 000 параметров. Задачи выполнялись на рабочем компьютере, часть замеров шла параллельно. Пустое значение означает отсутствие сопоставимого результата. Время генерации относится к сохранённым ответам и не включает тайм-ауты. Столбцы с запуском включают старт дочернего процесса и компиляцию, но исключают генерацию, проверку и загрузку сделанных ранее записей. В режиме AC численная линеаризация U-CUDA дополнена решением частотной системы в NumPy.</p></details></section>
@@REPETITIONS@@<a href="comparison.csv">Все замеры CSV</a><a href="channels.csv">По каналам CSV</a>@@DYNAMICS@@<a href="summary.json">Сводка JSON</a>
<div class="controls"><input id="query" aria-label="Поиск по схеме" placeholder="Название схемы"><select id="state" aria-label="Результат"><option value="">Все результаты</option>@@OPTIONS@@</select><span id="visible"></span></div>
<div class="scroll"><table><thead><tr><th>Схема</th><th>Проверка формул</th><th>Сохранённая модель</th><th>Метод</th><th>Точек</th><th>Размер</th><th>ng · В</th><th>U · В</th><th>Модель · В</th><th>ng · с</th><th>U · с</th><th>Модель · с</th><th>Модель CUDA · с</th></tr></thead>@@ROWS@@</table></div></main>
<script>const query=document.getElementById('query'),state=document.getElementById('state');
function filterRows(){let n=0;for(const row of document.querySelectorAll('tbody[data-case]')){row.hidden=(!row.dataset.case.includes(query.value.trim().toLowerCase())||state.value&&row.dataset.status!==state.value);if(!row.hidden)n++} document.getElementById('visible').textContent='Показано '+n}
query.oninput=state.onchange=filterRows;filterRows()</script></body></html>"""
if __name__ == "__main__":
    from flow import finalize

    out = Path(sys.argv[1]).resolve()
    for n in read(out / "suite.json"):
        d = out / n
        if (d / "result.json").is_file():
            finalize(d)
    print(render(out))
