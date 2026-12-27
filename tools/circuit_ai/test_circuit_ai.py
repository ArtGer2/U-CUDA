"""Offline regression tests. No credentials, web traffic, GPU or installed KiCad required."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from arithmetic import Model, parse, walk
from cases import inventory, prepare, read, write
from evaluate import compare, evaluate
from flow import export
from providers import SOL, api, environment, generate, http, models, prompt
from report import render


def answer(expr="-v"):
    return {
        "status": "ok",
        "reason": "ok",
        "states": [{"name": "v", "initial": 1, "expr": expr}],
        "algebraic": [],
        "outputs": [{"name": "out", "expr": "v"}],
    }


class Circuit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.d = self.root / "rc"
        self.src = self.root / "rc.cir"
        self.src.write_text(
            "RC\nR1 out 0 1k\nC1 out 0 1u IC=1\n.tran 1u 20u uic\n.save v(out)\n.control\nprint all\n  .endc\n.end\n",
            encoding="utf8",
        )
        self.c = prepare(self.d, self.src)
        (self.d / "expanded.cir").write_bytes((self.d / "input.cir").read_bytes())
        write(self.root / "suite.json", ["rc"])

    def test_project_workbook(self):
        src = self.root / "counter.kicad_sch"
        write(src.with_suffix(".kicad_pro"), {"schematic": {"ngspice": {"workbook_filename": "clock.wbk"}}})
        write(
            self.root / "clock.wbk",
            {
                "tabs": [
                    {
                        "commands": [".tran 1u 20u uic\n.shell bad", ".save all"],
                        "traces": [{"signal": "V(out)+2*V(/q1)"}],
                    },
                    {"commands": [".ac dec 10 1 1k"], "traces": [{"signal": "V(in)"}]},
                ]
            },
        )
        with patch("cases.load_source", return_value="test\nR1 /out /q1 10k\nV1 in 0 1\n.end\n"):
            c = prepare(self.d, src)
            self.assertEqual((c["count"], c["nodes"]), (20, ["/out", "/q1"]))
            self.assertNotIn(".shell", (self.d / "input.cir").read_text())
            c = prepare(self.d, src, analysis=".ac dec 100 1 1Meg")
            self.assertEqual((c["h"], c["nodes"]), (0, ["in"]))
            self.assertIn(".ac dec 100", (self.d / "input.cir").read_text())

    def test_library_retry(self):
        from cases import normalize_model_groups

        source = ".model dm pmos (vto={5*{a+1}} kp={b})\n* {5*{x}}\n"
        self.assertEqual(normalize_model_groups(source), source.replace("5*{a+1}", "5*(a+1)"))

    def test_context(self):
        deck = self.d / "expanded.cir"
        deck.write_text('.model sm d_state(state_file="clock.in")\n* state_file="ignored.in"\n')
        table = self.root / "clock.in"
        table.write_text("* comment\n0 1s 0 -> 2\n")
        write(self.d / "bias.json", {"vcc": 3.3})
        msg = prompt(self.d)
        self.assertIn("0 1s 0 -> 2", msg)
        self.assertNotIn("comment", msg)
        self.assertIn('"vcc": 3.3', msg)
        table.write_text("0 -> 1\n.control\n")
        with self.assertRaises(ValueError):
            prompt(self.d)
        deck.write_text('.model sm d_state(state_file="../clock.in")\n')
        with self.assertRaises(ValueError):
            prompt(self.d)

    def test_direct_and_cycle(self):
        a = answer()
        a["states"] = []
        a["algebraic"] = [
            {"name": "v", "expr": "v-2*w", "initial": 0},
            {"name": "w", "expr": "floor(t)-w", "initial": 0},
        ]
        m = Model(a, self.c, self.d)
        self.assertTrue(m.assignments)
        np.testing.assert_array_equal(m.direct(np.array([1.5, 2.1])), [[2], [4]])
        a["algebraic"][1]["expr"] = "w-v"
        self.assertFalse(Model(a, self.c, self.d).assignments)

    def test_refine_preserves_transient_source_defaults(self):
        from spice import refine_tran

        for source in ("PULSE(0 1 300n)", "EXP(0 1 300n)"):
            for opt, start, cap in [("", "0", 2e-7), (" UIC", "0", 2e-7), (" 1u 5n UIC", "1u", 1e-9)]:
                deck = f"edge\nV1 out 0 {source}\n.tran 1u 10u{opt}\n.end\n"
                lines = refine_tran(deck).splitlines()
                self.assertEqual(lines[1], f"V1 out 0 {source}")
                fields = lines[2].split()
                self.assertEqual(fields[:4], [".tran", "1u", "10u", start])
                self.assertAlmostEqual(float(fields[4]) / cap, 1)
                self.assertEqual(fields[5:], ["UIC"] if opt.endswith("UIC") else [])

    def traces(self, t, y, raw_t, raw_y):
        for name in ("ng", "fine"):
            np.savez(self.d / (name + ".npz"), t=t, y=y, raw_t=raw_t, raw_y=raw_y)
            write(self.d / (name + ".json"), {"samples": len(t), "solve_s": 0.1, "raw": len(raw_t)})

    def test_hidden_edges_and_tail(self):
        from evaluate import trial
        from flow import finalize

        t = np.arange(1, 21) * self.c["h"]
        a = dict(answer(), states=[], outputs=[{"name": "out", "expr": "0"}])
        for edge in (0, 0.25, 20.25):
            stop = 20.9 if edge > 20 else 20
            write(self.d / "case.json", dict(self.c, stop=stop * self.c["h"]))
            raw_t = np.unique(np.r_[0, t, np.array([edge, edge + 0.1, stop]) * self.c["h"]])
            raw_y = np.zeros((len(raw_t), 1))
            raw_y[np.argmin(abs(raw_t - edge * self.c["h"]))] = 5
            self.traces(t, np.zeros((len(t), 1)), raw_t, raw_y)
            row = trial(self.d, None, a)
            self.assertNotEqual(row["status"], "verified")
            self.assertEqual(row["error"]["max_V"], 5)
            write(self.d / "base.json", {"fine": True})
            write(self.d / "result.json", row)
            finalize(self.d)
            self.assertEqual(read(self.d / "model.ucmodel")["route"], "fine")

    def test_equal_time_edges_and_delayed_start(self):
        from evaluate import validation_grid

        h = self.c["h"]
        t = np.arange(2, 21) * h
        raw_t = np.r_[0, 2, 3, 3, 3, 20] * h
        raw_y = np.array([9, 0, 0, 5, 0, 0])[:, None]
        self.traces(t, np.zeros((len(t), 1)), raw_t, raw_y)
        grid, ref = validation_grid(self.d, dict(self.c, start=2 * h), 2)
        self.assertEqual(grid[0], 2 * h)
        self.assertEqual(grid[-1], self.c["stop"])
        np.testing.assert_array_equal(ref[grid == 3 * h, 0], [0, 5, 0])
        self.assertEqual(ref.max(), 5)

    def test_adaptive_rmse_uses_time(self):
        # A burst of extra samples at a constant level must not inflate its weight.
        t = np.r_[0, 0.05, 0.5, 0.5, np.linspace(0.6, 1, 200)]
        y = np.r_[np.zeros(3), np.ones(len(t) - 3)][:, None]
        m = compare(y, np.zeros_like(y), ["out"], t)
        self.assertAlmostEqual(m["worst_V"], np.sqrt(0.5))
        self.assertEqual(m["first5_V"], 0)

    def test_coarse_only_not_accepted(self):
        from evaluate import trial
        from flow import finalize
        from report import group

        t = np.arange(1, 21) * self.c["h"]
        y = np.ones((len(t), 1))
        for name in ("ng", "fine"):
            np.savez(self.d / (name + ".npz"), t=t, y=y)
            write(self.d / (name + ".json"), {"samples": len(t), "solve_s": 0.1})
        a = dict(answer(), states=[], outputs=[{"name": "out", "expr": "1"}])
        with self.assertRaisesRegex(ValueError, "adaptive"):
            trial(self.d, None, a)
        old = compare(y, y, ["out"])
        write(self.d / "base.json", {"fine": True, "native": {"delegated": False, "error": old}})
        write(self.d / "result.json", {"status": "verified", "error": old})
        self.assertIsNone(finalize(self.d))
        self.assertEqual(read(self.d / "model.ucmodel")["route"], "fine")
        self.assertEqual(group(self.d)[0]["status"], "legacy grid")

    def test_adaptive_fallback_replay(self):
        from flow import finalize, run_local

        t = np.arange(1, 21) * self.c["h"]
        raw_t = np.r_[0, t[0] / 2, t]
        y = np.zeros((len(t), 1))
        raw_y = np.r_[0, 5, y[:, 0]][:, None]
        self.traces(t, y, raw_t, raw_y)
        write(self.d / "base.json", {"fine": True})
        write(self.d / "result.json", {"status": "rejected"})
        finalize(self.d)

        def replay(folder, route):
            np.savez(folder / "fine.npz", t=t, y=y, raw_t=raw_t, raw_y=raw_y)
            write(folder / "fine.json", {"raw": len(raw_t)})

        path = self.d / "model.ucmodel"
        with patch("flow.reference", side_effect=replay):
            grid, observed = run_local(path, self.root / "again", lambda msg: None)
            np.testing.assert_array_equal(grid, raw_t)
            np.testing.assert_array_equal(observed, raw_y)
            legacy = read(path)
            del legacy["grid"]
            write(path, legacy)
            grid, observed = run_local(path, self.root / "legacy", lambda msg: None)
            np.testing.assert_array_equal(grid, t)
            np.testing.assert_array_equal(observed, y)

    def test_expression_off_grid_stop(self):
        from evaluate import trial
        from flow import finalize, run_local

        h = self.c["h"]
        end = 20.9 * h
        t = np.arange(1, 21) * h
        raw = np.r_[0, t, end]
        self.traces(t, t[:, None], raw, raw[:, None])
        a = dict(answer(), states=[], outputs=[{"name": "out", "expr": "t"}])
        write(self.d / "case.json", dict(self.c, stop=end))
        write(self.d / "answer-1.json", {"answer": a, "model": "test"})
        write(self.d / "base.json", {"fine": True})
        write(self.d / "result.json", dict(trial(self.d, None, a), attempt=1))
        finalize(self.d)
        grid, values = run_local(self.d / "model.ucmodel", self.root / "tail", lambda msg: None)
        np.testing.assert_array_equal(grid, raw[1:])
        np.testing.assert_array_equal(values[:, 0], grid)

    def test_internal_steps_are_checked(self):
        from evaluate import trial

        t = np.arange(1, 21) * self.c["h"]
        self.traces(t, np.ones((20, 1)), np.r_[0, t], np.ones((21, 1)))
        write(self.d / "candidate.time.json", {"exit": 0, "seconds": 0})
        write(
            self.d / "candidate.json",
            {"engine": "test", "vars": ["q0"], "initial": [1], "total_s": 0, "substeps": 4},
        )
        values = np.ones(80)
        values[2] = 6
        with patch("evaluate.command"):
            values.tofile(self.d / "candidate.bin")
            r = trial(self.d, None, answer(), substeps=4)
            self.assertNotEqual(r["status"], "verified")
            self.assertEqual(r["error"]["max_V"], 5)
            values.fill(1)
            values.tofile(self.d / "candidate.bin")
            self.assertEqual(trial(self.d, None, answer(), substeps=4)["status"], "verified")
            write(self.d / "case.json", dict(self.c, stop=20.9 * self.c["h"]))
            self.traces(t, np.ones((20, 1)), np.r_[0, t, 20.9 * self.c["h"]], np.ones((22, 1)))
            with self.assertRaisesRegex(ValueError, "TSTOP"):
                trial(self.d, None, answer(), substeps=4)

    def test_output_stride(self):
        from evaluate import measurements

        m = Model(answer(), self.c, self.d)
        write(self.d / "candidate.time.json", {"exit": 0, "seconds": 0})
        write(self.d / "candidate.json", {"engine": "test", "vars": ["q0"], "total_s": 0, "substeps": 4})
        t = np.arange(1, 21) * self.c["h"]
        path = self.d / "candidate.bin"
        np.arange(1, 81, dtype="<f8").tofile(path)
        y, _ = measurements(self.d, self.c, "candidate", t, m)
        np.testing.assert_array_equal(y[:, 0], np.arange(4, 81, 4))
        del y
        np.zeros(79).tofile(path)
        with self.assertRaises(ValueError):
            measurements(self.d, self.c, "candidate", t, m)

    def test_offline_artifact(self):
        from flow import finalize, run_local

        t = np.arange(1, 21) * self.c["h"]
        y = np.ones((20, 1))
        self.traces(t, y, np.r_[0, t], np.ones((21, 1)))
        write(self.d / "base.json", {"fine": True})
        a = dict(answer(), states=[], outputs=[{"name": "out", "expr": "1"}])
        with patch("providers.codex", return_value=a):
            checked = evaluate(self.d, None)
        self.assertIsNone(finalize(self.d))
        path = self.d / "model.ucmodel"
        self.assertEqual(read(path)["route"], "optimized")
        single = self.root / "single.ucmodel"
        single.write_bytes(path.read_bytes())
        with (
            patch("providers.generate", side_effect=AssertionError),
            patch("flow.reference", side_effect=AssertionError),
        ):
            grid, obs = run_local(single, self.root / "local", lambda s: None)
        np.testing.assert_array_equal(obs, y)
        np.testing.assert_array_equal(grid, t)
        self.assertTrue((self.root / "local" / "signals.html").is_file())
        write(self.d / "result.json", {"status": "rejected"})
        for delegated, route in [(True, "fine"), (False, "native")]:
            write(
                self.d / "base.json",
                {"fine": True, "native": {"delegated": delegated, "error": checked["error"]}},
            )
            finalize(self.d)
            self.assertEqual(read(path)["route"], route)
        (self.d / "fine.json").unlink()
        finalize(self.d)
        self.assertEqual(read(path)["route"], "ng")
        write(self.d / "case.json", dict(self.c, negative=True))
        finalize(self.d)
        self.assertFalse(path.exists())

    def test_bias_excludes_uic(self):
        from flow import expand

        (self.d / "expanded.cir").write_text("Q1 a b c model\n.tran 1n 10n UIC\n")
        with patch("flow.reference") as ref:
            expand(self.d)
            ref.assert_called_once_with(self.d, "expand")
        (self.d / "expanded.cir").write_text("Q1 a b c model\n.tran 1n 10n\n")
        with patch("flow.reference") as ref:
            expand(self.d)
            self.assertEqual(ref.call_args.args[1], "bias")

    def test_strict_retry(self):
        from jobs import strict_reference

        write(self.d / "ng.time.json", {"seconds": 0.1})

        def run(folder, stage, timeout):
            if stage == "fine":
                write(folder / "fine.time.json", {"exit": 124})
                (folder / "fine.log").write_text("slow")
                raise RuntimeError("timeout")
            self.assertEqual((stage, timeout), ("fine-gear", 60))

        with patch("jobs.reference", side_effect=run):
            strict_reference(self.d, lambda msg: None)
        self.assertEqual((self.d / "first-fine.log").read_text(), "slow")
        self.assertEqual(read(self.d / "fine-method.json")["stage"], "fine-gear")

    def test_large_ac(self):
        c = dict(self.c, h=0)
        a = dict(
            answer(),
            states=[],
            algebraic=[
                {"name": "v" + str(i), "expr": "v" + str(i) + "-1", "initial": 0} for i in range(56)
            ],
            outputs=[{"name": "out", "expr": "v55"}],
        )
        model = Model(a, c, None)
        np.testing.assert_allclose(model.ac(np.array([1.0, 10.0])), np.ones((2, 1)))
        with self.assertRaises(ValueError):
            model.ac(np.arange(10000))

    def test_refined_export(self):
        write(
            self.d / "result.json",
            {
                "status": "verified",
                "variables": 1,
                "attempt": 1,
                "substeps": 4,
                "error": {"coverage": {"stop": self.c["stop"]}},
            },
        )
        write(self.d / "answer-1.json", {"model": SOL, "answer": answer()})
        Model(answer(), dict(self.c, substeps=4), self.d)
        rec = read(export(self.d))
        self.assertEqual(float(rec["step_h"]), self.c["h"] / 4)
        self.assertEqual(float(rec["circuit_t_stop"]), self.c["stop"])

    def test_inventory(self):
        self.assertEqual(inventory(self.root), (["rc"], self.root))
        self.assertEqual(self.c["count"], 20)
        self.assertEqual(self.c["nodes"], ["out"])
        self.assertNotIn("print all", prompt(self.d))
        for bad in [[".."], ["X", "x"], ["../name"], ["drive:"], []]:
            write(self.root / "suite.json", bad)
            with self.assertRaises(ValueError):
                inventory(self.root)

    def test_pinned_ibis(self):
        from cases import pin_ibis

        p = self.root / "ibis" / "U1.cache"
        p.parent.mkdir()
        p.write_bytes(b"IBIS")
        text = pin_ibis('.include "' + p.as_posix() + '"', self.d)
        self.assertIn(self.d.as_posix(), text)
        self.assertEqual((self.d / "ibis/U1.cache").read_bytes(), b"IBIS")

    def test_analysis(self):
        c = prepare(self.d, self.src, analysis=".ac dec 10 1 1meg")
        self.assertEqual(c["h"], 0)
        self.assertNotIn(".tran", (self.d / "input.cir").read_text())
        for s in (".tran 0 1", ".tran 1u 10u\n.shell something"):
            with self.assertRaises(ValueError):
                prepare(self.d, self.src, analysis=s)

    def test_untrusted_math(self):
        for x in [
            "__import__('os')",
            "v.x",
            "v[0]",
            "foo(v)",
            "lambda: 5",
            "v and 2",
            "exp(v,1)",
            "1e309",
            "True",
            "t if v else 1",
        ]:
            with self.subTest(x=x), self.assertRaises(ValueError):
                Model(answer(x), self.c, self.d)
        self.assertEqual(walk(parse("min(3, -1, 2)"), {}, False), -1)
        self.assertFalse((self.d / "system.json").exists())

    def test_state_and_output(self):
        m = Model(answer("v**2+1e-8"), self.c, self.d)
        self.assertEqual(read(self.d / "system.json")["equations"], "q0' = ((q0^2)+0.00000001)")
        y = m.observe(np.arange(2), np.array([[2.0], [3.0]]), False)
        np.testing.assert_array_equal(y, [[2.0], [3.0]])
        a = answer()
        a["outputs"] *= 2
        with self.assertRaises(ValueError):
            Model(a, self.c, self.d)
        a = answer()
        a["states"] *= 2
        with self.assertRaises(ValueError):
            Model(a, self.c, self.d)

    def test_ac(self):
        a = answer()
        a["algebraic"] = [{"name": "v", "expr": "v*(1+s*0.001)-1", "initial": 0}]
        a["states"] = []
        m = Model(a, dict(self.c, h=0), self.d)
        f = np.array([1.0, 10.0, 10000.0])
        np.testing.assert_allclose(m.ac(f)[:, 0], 1 / (1 + 2j * np.pi * f * 0.001), rtol=1e-9)

    def test_extrema(self):
        from waveforms import indices

        y = np.zeros((60000, 3))
        y[4597, 0] = -8
        y[45206, 2] = 70
        chosen = indices(np.arange(len(y)), y)
        self.assertTrue({0, 4597, 45206, 59999} <= set(chosen))
        self.assertTrue(np.all(np.diff(chosen) > 0))

    def test_bound_gpu(self):
        from gpu import device_check

        write(self.d / "native.json", {"vars": list(range(65))})
        with self.assertRaisesRegex(ValueError, "64 variables"):
            device_check(self.d, None, "native")
        self.assertEqual(read(self.d / "native_gpu.time.json")["exit"], 125)

    def test_hidden_gpu_peak_excludes_speedup(self):
        from report import group, summarize

        y = np.ones((10, 1))
        good = dict(compare(y, y, ["out"]), coverage={"start": 0, "stop": self.c["stop"], "substeps": 1})
        bad = dict(good, uniform=[compare(2 * y, y, ["out"])])
        write(self.d / "ng.json", {"samples": 10})
        write(self.d / "result.json", {"status": "verified", "error": good, "solve_s": 1})
        write(self.d / "native_gpu.metrics.json", {"solve_s": 1, "error": good})
        for error, ok in [(bad, False), (good, True)]:
            write(self.d / "candidate_gpu.metrics.json", {"solve_s": 0.1, "error": error})
            row, _ = group(self.d)
            self.assertEqual("gpu_verified" in summarize([row]), ok)

    def test_compare(self):
        y = np.zeros((100, 2))
        r = y.copy()
        y[-1, 1] = 0.05
        q = compare(y, r, ["x", "y"])
        self.assertTrue(q["short"])
        self.assertFalse(q["full"])
        self.assertAlmostEqual(q["worst_V"], 0.005)
        y[0, 0] = np.nan
        for a in [y, y[:-1], y[:, :1]]:
            with self.assertRaises(ValueError):
                compare(a, r, ["x", "y"])

    def test_cache(self):
        with patch("providers.codex", return_value=answer()) as cli:
            self.assertEqual(generate(self.d, "codex", SOL), answer())
            self.assertEqual(generate(self.d, "codex", SOL, replay=True), answer())
            with self.assertRaises(ValueError):
                generate(self.d, "codex", "other", replay=True)
            (self.d / "expanded.cir").write_text("changed")
            with self.assertRaises(ValueError):
                generate(self.d, "codex", SOL, replay=True)
            cli.assert_called_once()

    def test_export_and_rejection(self):
        with patch("providers.codex", return_value=answer()):
            generate(self.d, "codex", SOL)
        Model(answer(), self.c, self.d)
        for status in (
            "drift",
            "rejected",
            "single reference",
            "unsupported",
            "stochastic",
            "no reference",
        ):
            write(self.d / "result.json", {"status": status, "variables": 1, "attempt": 1})
            self.assertIsNone(export(self.d))
        write(self.d / "result.json", {"status": "verified", "variables": 1, "attempt": 1})
        self.assertIsNone(export(self.d))  # Old result with no inter-sample check.
        write(
            self.d / "result.json",
            {
                "status": "verified",
                "variables": 1,
                "attempt": 1,
                "error": {"coverage": {"stop": self.c["stop"]}},
            },
        )
        rec = read(export(self.d))
        self.assertEqual(rec["kind"], "dae")
        self.assertEqual(rec["init_conditions"], {"q0": "1.0"})
        self.assertTrue(rec["note"].startswith("Circuit AI / "))

    def test_cancel(self):
        with patch("providers.codex") as cli:
            with self.assertRaises(InterruptedError):
                evaluate(self.d, None, cancel=lambda: True)
            cli.assert_not_called()

    def test_outcome_and_report(self):
        t = np.arange(1, 21) * 1.0e-6
        self.traces(t, np.ones((20, 1)), np.r_[0, t], np.ones((21, 1)))
        write(self.d / "ng.time.json", {"seconds": 0.2})
        a = {
            "status": "ok",
            "states": [],
            "algebraic": [],
            "reason": "",
            "outputs": [{"name": "out", "expr": "1"}],
        }
        with patch(
            "providers.codex", side_effect=[dict(a, outputs=[{"name": "out", "expr": "10"}]), a]
        ) as cli:
            r = evaluate(self.d, None)
            self.assertEqual(r["history"], ["rejected", "verified"])
            self.assertEqual(cli.call_count, 2)
            self.assertIsNone(export(self.d))
        write(self.d / "base.json", {"fine": True})
        self.assertEqual(render(self.root)["statuses"], {"verified": 1})
        self.assertTrue((self.d / "signals.html").is_file())
        self.assertIn("tbody[data-case]", (self.root / "Report.html").read_text(encoding="utf8"))
        write(self.d / "failure.json", {"reason": "<img src=x>"})
        render(self.root)
        self.assertIn("&lt;img src=x&gt;", (self.root / "Report.html").read_text(encoding="utf8"))
        with patch("providers.codex") as cli:
            self.assertEqual(evaluate(self.d, None, replay=True)["status"], "verified")
            cli.assert_not_called()


class Access(unittest.TestCase):
    @patch("http.client.HTTPSConnection")
    def test_api(self, conn):
        r = conn.return_value.getresponse.return_value
        r.status = 200
        key = "test-only-credential"
        for p in ("anthropic", "openai"):
            r.read.return_value = b'{"data":[{"id":"model-a"},{"id":"bad id"}]}'
            self.assertEqual(models(p, key), ["model-a"])
            payload = json.dumps(answer())
            r.read.return_value = json.dumps(
                {
                    "content": [{"type": "text", "text": payload}],
                    "output": [{"content": [{"type": "output_text", "text": payload}]}],
                }
            ).encode()
            self.assertEqual(api(p, "test-model", key, "query"), answer())
            req = conn.return_value.request.call_args.args
            self.assertEqual(req[0], "POST")
            self.assertEqual(req[3]["Authorization"], "Bearer " + key)
            self.assertNotIn(key.encode(), req[2])
            self.assertEqual(json.loads(req[2])["model"], "test-model")
            conn.return_value.close.assert_called()
        r.status = 302
        with self.assertRaisesRegex(RuntimeError, "302"):
            http("anthropic", key, "/")
        r.status = 200
        r.read.return_value = key.encode()
        with self.assertRaisesRegex(RuntimeError, "network or response error"):
            models("openai", key)

    def test_no_cli_secret(self):
        with patch.dict(
            os.environ, OPENAI_API_KEY="x", ANTHROPIC_AUTH_TOKEN="x", CLAUDE_CODE_OAUTH_TOKEN="x"
        ):
            env = environment()
            self.assertFalse(
                any(k in env for k in ("OPENAI_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"))
            )
        with (
            patch("providers.shutil.which", return_value="claude"),
            patch("providers.subprocess.run") as cmd,
        ):
            cmd.return_value.returncode = 0
            cmd.return_value.stdout = json.dumps({"structured_output": answer()}).encode()
            self.assertEqual(api("claude", "sonnet", "not-a-command-line-key", "input"), answer())
            self.assertNotIn("not-a-command-line-key", str(cmd.call_args))
            self.assertIn("--tools", cmd.call_args.args[0])

    def test_panel(self):
        import tkinter as tk

        from panel import AUTH, Panel

        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        p = Panel(root)
        for label, provider in AUTH.items():
            p.v["token"].set("example-token")
            p.v["auth"].set(label)
            p.switch()
            self.assertEqual(p.v["token"].get(), "")
            self.assertTrue(p.token.cget("show"))
            self.assertEqual(p.token.instate(["disabled"]), provider in ("codex", "claude"))
            if provider == "codex":
                self.assertEqual(p.v["model"].get(), SOL)


if __name__ == "__main__":
    unittest.main()
