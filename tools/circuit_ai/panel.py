"""Optional model selection and circuit validation panel launched from Library / DAE."""

import os
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

try:
    from cases import copy_case, inventory, prepare, read, write
    from flow import ROUTES, defaults, executable, expand, process, result_dir, run_local, setup_env
    from jobs import native
    from providers import OLLAMA_DAE_MODEL, OLLAMA_MODEL, OLLAMA_PROVIDERS, REDUCERS, SOL, models, prompt
    from report import render
except ImportError as ex:
    if __name__ == "__main__":
        messagebox.showerror("Circuit AI", "Установите Python с NumPy.\n" + str(ex))
    raise
AUTH = {
    "Автопроверка · без ИИ": "auto",
    "Сначала алгоритмы · затем ChatGPT": "hybrid",
    "ChatGPT · Codex": "codex",
    "Сокращение ДАУ · без ИИ": "reduce",
    "Ollama · сокращение ДАУ": "ollama-dae",
    "Ollama · вывод уравнений": "ollama",
    "OpenAI · API": "openai",
    "Claude · Anthropic API": "anthropic",
    "Claude Code · CLI": "claude",
}
PRESET = {
    "auto": ["U-CUDA / ngspice"],
    "hybrid": [SOL],
    "codex": [SOL],
    "ollama": [OLLAMA_MODEL],
    "ollama-dae": [OLLAMA_DAE_MODEL],
    "reduce": ["native-order"],
    "openai": [],
    "anthropic": [],
    "claude": ["sonnet", "opus", "haiku"],
}


class Panel:
    def __init__(self, root, source=""):
        self.root = root
        root.title("U-CUDA   /   Оптимизация схемы")
        root.geometry("830x710")
        root.minsize(720, 665)
        root.option_add("*Font", "{Segoe UI} 10")
        style = ttk.Style()
        style.configure("TButton", padding=(10, 5))
        style.configure("Title.TLabel", font=("Segoe UI Semibold", 18))
        self.q = queue.Queue()
        self.running = False
        self.cancel = threading.Event()
        self.folder = None
        self.v = {
            k: tk.StringVar()
            for k in ("path", "probes", "analysis", "auth", "model", "token", "folder", "status", "cache")
        }
        self.v["path"].set(source)
        self.v["folder"].set(str(defaults()))
        self.v["auth"].set(next(iter(AUTH)))
        self.v["status"].set("Готово к запуску")
        self.ps = tk.BooleanVar()
        self.gpu = tk.BooleanVar()
        self.retry = tk.BooleanVar(value=True)
        a = ttk.Frame(root, padding=(24, 14))
        a.pack(fill="both", expand=True)
        a.columnconfigure(1, weight=1)
        ttk.Label(a, text="Оптимизация схемы", style="Title.TLabel").grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 8)
        )

        def field(row, text, k, button=None, func=None):
            ttk.Label(a, text=text).grid(row=row, column=0, sticky="w", padx=(0, 10))
            e = ttk.Entry(a, textvariable=self.v[k])
            e.grid(row=row, column=1, columnspan=1 if button else 2, sticky="ew", pady=4)
            if button:
                ttk.Button(a, text=button, command=func).grid(row=row, column=2, padx=(8, 0), sticky="ew")
            return e

        field(1, "Схема или набор", "path", "Выбрать…", self.choose)
        field(2, "Узлы напряжения", "probes")
        field(3, "Анализ", "analysis")
        ttk.Label(
            a,
            text="Пусто — из схемы. Пример узлов   x y n drive     ·     Пример анализа   .tran 0.2u 12m 0 0.2u UIC",
            foreground="#426069",
        ).grid(row=4, column=0, columnspan=3, sticky="w", pady=3)
        ttk.Separator(a).grid(row=5, column=0, columnspan=3, sticky="ew", pady=9)
        ttk.Label(a, text="Подключение").grid(row=6, column=0, sticky="w")
        self.auth = ttk.Combobox(a, state="readonly", values=list(AUTH), textvariable=self.v["auth"])
        self.auth.grid(row=6, column=1, columnspan=2, sticky="ew")
        self.auth.bind("<<ComboboxSelected>>", self.switch)
        self.token = field(7, "Ключ или токен", "token", "Очистить", lambda: self.v["token"].set(""))
        self.token.configure(show="•")
        ttk.Label(a, text="Модель").grid(row=8, column=0, sticky="w")
        self.model = ttk.Combobox(a, textvariable=self.v["model"])
        self.model.grid(row=8, column=1, sticky="ew")
        self.refresh = ttk.Button(a, text="Список моделей", command=self.list_models)
        self.refresh.grid(row=8, column=2, sticky="ew", padx=(8, 0))
        self.hint = ttk.Label(a, foreground="#426069")
        self.hint.grid(row=9, column=0, columnspan=3, sticky="w", pady=6)
        field(10, "Папка результатов", "folder", "Изменить…", lambda: self.directory("folder"))
        field(11, "Повтор без сети", "cache", "Выбрать…", lambda: self.directory("cache"))
        ttk.Label(
            a,
            text="Для повтора выберите каталог схемы с answer-1.json или корень набора с suite.json.",
            foreground="#426069",
        ).grid(row=12, column=0, columnspan=3, sticky="w")
        row = ttk.Frame(a)
        row.grid(row=13, columnspan=3, sticky="ew", pady=9)
        for label, var in [
            ("Совместимость PSpice", self.ps),
            ("Повтор при ошибке", self.retry),
            ("Сверить с CUDA", self.gpu),
        ]:
            ttk.Checkbutton(row, text=label, variable=var).pack(side="left", padx=(0, 16))
        actions = ttk.Frame(a)
        actions.grid(row=14, columnspan=3, sticky="ew")
        self.buttons = []
        for title, fn in [
            ("Посмотреть запрос", lambda: self.start(True)),
            ("Рассчитать", lambda: self.start(False)),
        ]:
            b = ttk.Button(actions, text=title, command=fn)
            b.pack(side="left", padx=(0, 6))
            self.buttons.append(b)
        self.stop = ttk.Button(actions, text="Стоп", command=self.halt, state="disabled")
        self.stop.pack(side="left")
        self.open = ttk.Button(
            actions, text="Папка", command=lambda: self.open_path(False), state="disabled"
        )
        self.open.pack(side="right")
        self.report = ttk.Button(
            actions, text="Отчёт", command=lambda: self.open_path(True), state="disabled"
        )
        self.report.pack(side="right", padx=6)
        self.bar = ttk.Progressbar(a, mode="indeterminate")
        self.bar.grid(row=15, column=0, columnspan=3, sticky="ew", pady=(12, 5))
        ttk.Label(a, textvariable=self.v["status"], wraplength=665).grid(
            row=16, column=0, columnspan=3, sticky="w"
        )
        self.log = tk.Text(
            a,
            height=6,
            wrap="word",
            relief="flat",
            padx=10,
            pady=6,
            state="disabled",
            font=("Consolas", 10),
        )
        self.log.grid(row=17, column=0, columnspan=3, sticky="nsew", pady=(6, 0))
        a.rowconfigure(17, weight=1)
        root.update_idletasks()
        w = min(max(a.winfo_reqwidth() + 8, 830), root.winfo_screenwidth() - 20)
        h = min(max(a.winfo_reqheight() + 10, 710), root.winfo_screenheight() - 90)
        root.minsize(min(w, 800), min(h, 660))
        root.geometry(f"{w}x{h}")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.switch()
        root.after(100, self.poll)

    def switch(self, event=None):
        k = AUTH[self.v["auth"].get()]
        self.v["token"].set("")
        self.model["values"] = PRESET[k]
        self.model.configure(state="disabled" if k in ("auto", "reduce") else "normal")
        self.v["model"].set((PRESET[k] or [""])[0])
        api = k in ("openai", "anthropic")
        can_auth = api or k in OLLAMA_PROVIDERS
        self.token.configure(state="normal" if can_auth else "disabled")
        self.refresh.configure(state="normal" if can_auth and not self.running else "disabled")
        if k == "auto":
            self.hint["text"] = "Локально · проверка ДАУ, сокращение, замер времени и выбор решателя."
            return
        if k == "hybrid":
            self.hint["text"] = "Codex по подписке только при неудаче локальной проверки. Резервный расчёт в ngspice."
            return
        if k == "reduce":
            self.hint["text"] = "Локальные подстановки в исходном порядке. Запросов к модели нет."
            return
        if k in OLLAMA_PROVIDERS:
            action = (
                "Модель выбирает порядок подстановок." if k == "ollama-dae" else "Модель выводит формулы."
            )
            self.hint["text"] = "127.0.0.1:11434 · Токен необязателен, вводите без Bearer. " + action
            return
        self.hint["text"] = (
            "API оплачивается отдельно. Ключ в памяти до завершения запроса. Можно ввести ID модели вручную."
            if api
            else "Используется текущий вход в "
            + ("Codex через ChatGPT." if k == "codex" else "Claude Code.")
            + " Можно ввести ID модели вручную."
        )

    def choose(self):
        p = filedialog.askopenfilename(
            filetypes=[
                ("Схемы и наборы", "*.cir *.net *.sp *.spice *.kicad_sch *.ucmodel suite.json"),
                ("Все файлы", "*"),
            ]
        )
        if p:
            self.v["path"].set(p)
            for k in ["analysis", "probes", "cache"]:
                self.v[k].set("")

    def directory(self, k):
        p = filedialog.askdirectory()
        if p:
            self.v[k].set(p)

    def list_models(self):
        key = self.v["token"].get().strip()
        p = AUTH[self.v["auth"].get()]
        if not key and p not in OLLAMA_PROVIDERS:
            return self.warn("Введите API-ключ для списка моделей.")
        self.begin(lambda: self.q.put(("models", models(p, key))))

    def warn(self, s):
        messagebox.showwarning("U-CUDA", s, parent=self.root)

    def send(self, s):
        self.q.put(("log", str(s)))

    def start(self, preview):
        v = {k: x.get().strip() for k, x in self.v.items()}
        src = Path(v["path"]).resolve()
        if not src.is_file():
            return self.warn("Выберите файл схемы, model.ucmodel или suite.json.")
        if src.suffix.lower() == ".ucmodel":
            if preview:
                self.send("Локальная модель. Данные не отправляются провайдеру.")
                return
            v["token"] = ""
            self.v["token"].set("")
            if not messagebox.askokcancel(
                "Локальный расчёт",
                "Запустить сохранённую модель без обращения к ИИ? Открывайте только доверенные схемы и модели.",
                parent=self.root,
            ):
                return

            def local():
                out = result_dir(Path(v["folder"]).resolve(), src.parent.name)
                self.q.put(("folder", out))
                run_local(src, out, self.send)

            return self.begin(local)
        try:
            names, batch = inventory(src)
        except Exception as e:  # noqa: BLE001 - record failure and continue the independent run
            return self.warn(str(e))
        if batch and (v["analysis"] or v["probes"] or self.ps.get()):
            return self.warn(
                "Узлы, анализ и PSpice для набора берутся из case.json. Очистите ручные настройки."
            )
        provider = AUTH[v["auth"]]
        cache = Path(v["cache"]).resolve() if v["cache"] else None
        if provider == "auto" and cache:
            return self.warn("Очистите кэш ответов ИИ для локальной автопроверки.")
        if provider == "auto" and preview:
            self.send("В режиме автопроверки запрос не формируется. Схема остаётся на компьютере.")
            return
        api = provider in ("openai", "anthropic")
        if not preview and not v["model"]:
            return self.warn("Укажите модель.")
        if not preview and not cache and api and not v["token"]:
            return self.warn("Введите ключ выбранного провайдера.")
        if not preview and not cache and provider not in ("auto", "reduce"):
            count = 2 if self.retry.get() else 1
            if provider in OLLAMA_PROVIDERS:
                details = "Запросы к Ollama на 127.0.0.1:11434 " + (
                    "с токеном." if v["token"] else "без токена."
                )
            elif api:
                details = "Возможна отдельная оплата API."
            else:
                details = "Используется авторизация CLI."
            if provider == "hybrid":
                details += " Отправка только при неудаче локальной проверки и наличии уточнённого расчёта."
            payload = (
                "уравнения ДАУ, имена переменных и диагностику"
                if provider == "ollama-dae"
                else "раскрытые схемы, узлы, рабочие точки DC, таблицы переходов и диагностику"
            )
            if not messagebox.askokcancel(
                "Локальная модель" if provider in OLLAMA_PROVIDERS else "Отправка схемы",
                f"{v['auth']}  /  {v['model']}\n\nФайл {src.name}. Схем в задании — {len(names)}. Провайдер получит {payload}. До {count * len(names)} запросов.\n"
                + details,
                parent=self.root,
            ):
                return
        ps = self.ps.get()
        gpu = self.gpu.get()
        attempts = 2 if self.retry.get() else 1
        if not preview:
            self.v["token"].set("")
        if preview or cache:
            v["token"] = ""
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")

        def work():
            out = result_dir(Path(v["folder"]).resolve(), src.stem)
            self.q.put(("folder", out))
            write(out / "suite.json", names)
            good = 0
            for index, name in enumerate(names, 1):
                if self.cancel.is_set():
                    raise InterruptedError("Остановлено")
                d = out / name
                d.mkdir()
                self.send(f"{index}/{len(names)}   {name}")
                try:
                    if batch:
                        copy_case(batch / name, d)
                    else:
                        prepare(d, src, v["probes"].split(), ps=ps, analysis=v["analysis"])
                    if preview:
                        expand(d, notify=self.send)
                        if provider in REDUCERS:
                            native(d, executable())
                        text = prompt(d, provider="codex" if provider == "hybrid" else provider)
                        (d / "preview.txt").write_text(text, encoding="utf8")
                        self.send(text)
                        continue
                    cached = (
                        (cache / name if batch or (cache / name).is_dir() else cache) if cache else None
                    )
                    result = process(
                        d,
                        provider,
                        v["model"],
                        v["token"],
                        attempts,
                        gpu,
                        cached,
                        self.send,
                        self.cancel.is_set,
                    )
                    from report import STATUS

                    if provider in ("auto", "hybrid"):
                        saved = d / "model.ucmodel"
                        route = read(saved)["route"] if saved.is_file() else ""
                        if route in ("native", "optimized", "events"):
                            self.send("Все выходы прошли проверку. " + ROUTES[route])
                            good += 1
                        elif route:
                            self.send("Используйте model.ucmodel для расчёта через ngspice. ДАУ не подтверждена.")
                            if (d / "statistical.ucmodel").is_file():
                                self.send("Для анализа распределений и спектра доступна statistical.ucmodel. "
                                          "Значения в отдельные моменты времени расходятся с ngspice.")
                        else:
                            self.send("Расчёт недоступен. " + STATUS.get(result["status"], result["status"]))
                    else:
                        self.send(STATUS.get(result["status"], result["status"]))
                        good += result["status"] == "verified"
                    if any(d.glob("*.ucuda.json")):
                        self.send(
                            "Откройте «Папка», затем каталог схемы. В U-CUDA выберите Import checked copy… и файл *.ucuda.json."
                        )
                except InterruptedError:
                    raise
                except Exception as err:  # noqa: BLE001 - isolate a failed circuit in the queue
                    write(d / "failure.json", {"reason": str(err)[:400]})
                    self.send("Ошибка: " + str(err)[:400])
                if not preview:
                    render(out)
            if preview:
                self.send("Предпросмотр завершён. Запросы не отправлялись.")
            elif batch:
                self.send(f"Готово. Прошли проверку {good} из {len(names)}.")

        self.begin(work)

    def begin(self, fn):
        if self.running:
            return
        self.running = True
        self.cancel.clear()
        self.bar.start(14)
        self.auth.configure(state="disabled")
        self.refresh.configure(state="disabled")
        for b in self.buttons:
            b.configure(state="disabled")
        self.stop.configure(state="normal")
        self.v["status"].set("Выполняется…")

        def target():
            try:
                fn()
            except Exception as e:  # noqa: BLE001 - record failure and continue the independent run
                self.send("Ошибка: " + str(e)[:800])
            finally:
                self.q.put(("end", None))

        threading.Thread(target=target, daemon=True).start()

    def halt(self):
        self.cancel.set()
        self.v["status"].set("Остановка после текущего этапа…")

    def close(self):
        if self.running:
            self.halt()
            return
        self.root.destroy()

    def open_path(self, report):
        path = (
            self.folder / ("Report.html" if (self.folder / "Report.html").exists() else "signals.html")
            if report
            else self.folder
        )
        if path and path.exists():
            os.startfile(str(path))

    def poll(self):
        while not self.q.empty():
            kind, x = self.q.get_nowait()
            if kind == "models":
                self.model["values"] = x
                if self.v["model"].get() not in x:
                    self.v["model"].set(x[0] if x else "")
                self.v["status"].set(f"Доступно моделей: {len(x)}")
            elif kind == "log":
                self.v["status"].set(x[:120])
                self.log.configure(state="normal")
                self.log.insert("end", x + "\n")
                self.log.see("end")
                self.log.configure(state="disabled")
            elif kind == "folder":
                self.folder = x
                self.open.configure(state="normal")
                self.report.configure(state="disabled")
            elif kind == "end":
                self.bar.stop()
                self.running = False
                self.auth.configure(state="readonly")
                self.stop.configure(state="disabled")
                if AUTH[self.v["auth"].get()] in ("openai", "anthropic", *OLLAMA_PROVIDERS):
                    self.refresh.configure(state="normal")
                for b in self.buttons:
                    b.configure(state="normal")
                if self.folder and any(
                    (self.folder / f).is_file() for f in ("Report.html", "signals.html")
                ):
                    self.report.configure(state="normal")
        self.root.after(100, self.poll)


def verify_open(panel):
    source = Path(panel.v["path"].get())
    if source.suffix.lower() not in (".kicad_sch", ".cir", ".net", ".sp", ".spice"):
        panel.send("Для автоматической проверки выберите схему KiCad или SPICE.")
        return
    panel.v["auth"].set(next(k for k, v in AUTH.items() if v == "auto"))
    panel.switch()
    panel.start(False)


if __name__ == "__main__":
    setup_env()
    root = tk.Tk()
    panel = Panel(root, sys.argv[1] if len(sys.argv) > 1 else "")
    if sys.argv[2:] == ["--verify-open"]:
        root.after_idle(lambda: verify_open(panel))
    root.mainloop()
