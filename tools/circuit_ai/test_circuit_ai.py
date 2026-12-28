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


class CircuitFixture(unittest.TestCase):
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

    def dae(self, residual="i + u"):
        raw = dict(
            vars="u",
            alg="i",
            equations="u' = i/c1\n0 = " + residual,
            values={"c1": "1u"},
            initial={"u": 1.0, "i": -1.0},
            nodes=[["out", "i"]],
        )
        write(self.d / "native-system.json", raw)
        return raw


class StatisticalVerification(CircuitFixture):
    @staticmethod
    def series():
        t = 2*np.pi*np.arange(20480)/64
        y = np.column_stack((np.cos(t), np.sin(t)))
        return y, np.roll(y, 8, axis=0)

    def test_equivalence_and_direction(self):
        from statistical_check import assess

        ref, ng = self.series()
        x = np.roll(ref, -8, axis=0)
        def check(a):
            return assess(a, ng, ref, ["u", "v"], {"ok": True})

        stats = check(x)
        self.assertEqual(stats["status"], "similar")
        self.assertEqual(stats["uncertainty"], check(x)["uncertainty"])
        self.assertEqual(stats["samples"], 19456)
        self.assertFalse(stats["strict"])
        reverse = check(x[::-1])
        self.assertEqual(reverse["status"], "different")
        self.assertIn("lagged_covariance", reverse["local"]["failed"])
        self.assertEqual(check(x*2)["status"], "different")
        jump = x.copy()
        jump[8000:13200, 1] += 1
        self.assertIn("window_w1", check(jump)["local"]["failed"])
        self.assertEqual(check(x[:-1])["status"], "not_applicable")
        x[200, 0] = np.nan
        self.assertEqual(check(x)["status"], "not_applicable")

    def test_uncertainty_and_inadequate_controls(self):
        from statistical_check import assess, bounds

        ref, ng = self.series()
        names = ["x","y"]
        self.assertIsNone(bounds(ref, ref, len(ref)//10))
        self.assertEqual(assess(ref, ng, ref, names, {"ok": False})["status"], "inconclusive")
        self.assertEqual(assess(ref, ng*3, ref, names, {"ok": True})["status"], "inconclusive")
        self.assertEqual(assess(ng, ref, ref, names, {"ok": True})["status"], "not_applicable")
        self.assertEqual(assess(ref[:1024], ng[:1024], ref[:1024], names, {"ok": True})["status"], "not_applicable")
        a = np.column_stack((ref, np.zeros(len(ref))))
        b = a.copy()
        b[-1, 2] += .1
        self.assertEqual(assess(b, a, a, names+["z"], {"ok": True})["status"], "different")

    def test_separate_statistical_replay(self):
        from flow import finalize, run_local
        from statistical_check import assess

        ref, ng = self.series()
        names = ["u","v"]
        c = dict(self.c, verify_native=True, count=len(ref), stop=len(ref)*1e-6, nodes=names)
        write(self.d / "case.json", c)
        for tag, y in (("ng", ng), ("fine", ref)):
            write(self.d / (tag + ".json"), {"raw":len(y)})
            np.savez(self.d / (tag + ".npz"), t=np.arange(1, len(ref)+1)*c["h"], y=y)
        err = compare(ng, ref, names)
        err.update(coverage=dict(start=0., stop=c["stop"], substeps=1))
        write(self.d / "base.json", dict(fine=True, native=dict(error=err, delegated=False)))
        write(self.d / "result.json", dict(status="drift", selection=dict(chosen="ngspice", statistics="similar")))
        stats = assess(ng, ng, ref, names, {"ok":True})
        stats.update(source="native", stop_s=c["stop"], step_s=c["h"])
        evidence = self.d / "statistics.json"
        write(evidence, stats)
        self.assertIsNone(finalize(self.d))
        self.assertEqual(read(self.d / "model.ucmodel")["route"], "fine")
        alt = self.d / "statistical.ucmodel"
        self.assertEqual(read(alt)["route"], "statistical")
        self.assertFalse(list(self.d.glob("*.ucuda.json")))
        write(evidence, dict(stats, status="inconclusive"))
        with self.assertRaises(ValueError):
            run_local(alt, self.root / "stale")
        finalize(self.d)
        self.assertFalse(alt.exists())

    def test_zero_equilibrium_requires_unforced_net(self):
        from automatic import unforced

        write(self.d / "bias.json", {"out": 0., "g": 0.})
        original = "m1 out g 0 fet\n.model fet vdmosn ( )\nc1 out 0 1u\n.tran 1u 20u\n.end"
        def check(deck):
            (self.d / "expanded.cir").write_text(deck)
            return unforced(self.d, self.c)

        self.assertTrue(check(original))
        self.assertFalse(check("v1 g 0 pulse(0 1 1u 1u 1u 1u 4u)\n"+original))
        self.assertFalse(check(original.replace("1u\n.tran","1u ic=1\n.tran")))
        self.assertFalse(check(original.replace("20u","20u uic")))
        write(self.d / "bias.json", {"out": 1.})
        self.assertFalse(check(original))

    def test_adc_breakpoints_ignore_outputs(self):
        from events import adc_breakpoints

        deck = ("v1 x 0 pulse(0 5 1u 1u 1u 10u 24u)\na1 [x] [b] cmp\n"
                ".model cmp adc_bridge(in_low=.3 in_high=3.5)\n.tran 1u 20u\n.end")
        t = adc_breakpoints(deck, self.c)
        self.assertEqual(len(t), 8)
        np.testing.assert_allclose(t[::2], np.array([1.06, 1.7, 12.3, 12.94])*1e-6, atol=1e-15)
        self.assertTrue(np.all(np.diff(t)>0))
        self.assertEqual(adc_breakpoints(deck, dict(self.c, h=0)), [])
        self.assertEqual(adc_breakpoints(deck.replace("pulse", "bad"), self.c), [])

    def test_longer_observation_preserves_original_step_and_initial_conditions(self):
        from long_observation import extended_case

        c = dict(self.c, verify_native=True)
        net = "C1 x 0 1u IC=1\n.tran 1u 20u 0 0.1u UIC\n.end"
        cfg, new = extended_case(c, net, 4)
        self.assertEqual(new, net.replace("20u", str(c["stop"] * 4)))
        self.assertEqual(cfg["h"], c["h"])
        self.assertEqual(cfg["count"], 80)
        self.assertEqual(c["count"], 20)
        self.assertEqual(extended_case(c, "* Vkick x 0 PULSE(0 1)\n"+net, 4)[0], cfg)
        with self.assertRaises(ValueError):
            extended_case(c, "V1 x 0 SIN(0 1 1k)\n"+net, 4)
        with self.assertRaises(ValueError):
            extended_case(dict(c, noise=True), net, 16)
        with self.assertRaises(ValueError):
            extended_case(c, net, 1000000)


class P0(CircuitFixture):
    def test_schmitt_thresholds(self):
        from events import edges, source

        times = edges(source("sin(0 1 1k)"), -.3, .3, .001)
        first = np.arcsin(.3) / (2000*np.pi)
        self.assertEqual([v for _, v in times], [0, 1, 0])
        np.testing.assert_allclose([t for t, _ in times[1:]], [first, first+.0005])
        self.assertEqual(edges(source("pwl(0 0 1 2 2 1 3 2 4 0)"), .5, 1.5, 4),
                         [(0., 0), (.75, 1), (3.75, 0)])

    def test_switch_split_between_samples_and_replay(self):
        from automatic import finish
        from events import solve
        from flow import finalize, run_local

        deck = ("v1 p 0 1\nv2 ctl 0 pwl(0 0 3u 1)\ns1 p out ctl 0 sw1\n"
                ".model sw1 sw(ron=1 roff=1meg vt=0.4 vh=0.1)\nc1 out 0 1u\n.tran 1u 20u uic\n.end")
        (self.d / "expanded.cir").write_text(deck)
        t = np.arange(1, 21)*1e-6
        raw = np.r_[0., 1e-6, 1.5e-6, t[1:]]
        def exact(grid):
            return -np.expm1(-(np.minimum(grid, 1.5e-6) + np.maximum(grid-1.5e-6, 0)*1e6))[:, None]
        np.testing.assert_allclose(solve({"deck":deck}, self.c, t), exact(t))
        for tag in ("ng", "fine"):
            write(self.d / (tag + ".json"), {"raw": len(raw)})
            np.savez(self.d / (tag + ".npz"), t=t, y=exact(t), raw_t=raw, raw_y=exact(raw))
        write(self.d / "base.json", dict(fine=True))
        with patch("evaluate.evaluate") as ask:
            r = finish(self.d, None, dict(selection={"chosen": "ngspice"}), print, lambda: False, SOL)
            ask.assert_not_called()
        self.assertEqual(r["selection"]["chosen"], "events")
        self.assertIsNone(finalize(self.d))
        self.assertFalse(list(self.d.glob("*.ucuda.json")))
        _, y = run_local(self.d / "model.ucmodel", self.root / "replay")
        np.testing.assert_allclose(y, exact(t))

    def test_logic_state_and_pwm(self):
        from events import solve

        clock = "vclk clk 0 pulse(0 1 1u 1u 1u 2u 8u)\na1 [clk] [c] adc\n.model adc adc_bridge(in_low=.2 in_high=.8)\n"
        dac = "a4 [z] [out] dac\n.model dac dac_bridge(out_low=0 out_high=5 t_rise=1n t_fall=1n)\n"
        table = {"states.in": ["0 0s 1 -> 1", "1 1s 1 -> 0"]}
        t = np.array([0., 3., 7., 11.])*1e-6
        for deck, values in [
            (clock + "a3 c z inv\n.model inv d_inverter()\n", [5, 0, 5, 0]),
            (clock + "a2 [one] c zero [z] ff\n.model ff d_state(state_file=\"states.in\")\n"
             "a3 one up\n.model up d_pullup()\na5 zero down\n.model down d_pulldown()\n", [0, 5, 5, 0]),
            ("v1 input 0 .5\na2 %vd input 0 z pwm\n.model pwm d_pwm(cntl_array=[0 1] "
             "dc_array=[.1 .9] frequency=100k)\n", [0, 0, 5, 0]),
        ]:
            program = {"deck": dac+deck, "tables": table}
            np.testing.assert_allclose(solve(program, self.c, t)[:, 0], values)
        with self.assertRaises(ValueError):
            solve({"deck": dac + "a3 z z inv\n.model inv d_inverter()", "tables": {}}, self.c, t)

    def test_hybrid_gate_and_no_overwrite(self):
        from automatic import finish

        def check(choice):
            return finish(self.d, None, dict(selection={"chosen": choice}), print, lambda: False, SOL)
        saved = self.d / "answer-1.json"
        write(saved, {"local": True})
        with patch("evaluate.evaluate") as ask:
            write(self.d / "base.json", dict(fine=False))
            check("ngspice")
            write(self.d / "base.json", dict(fine=True))
            check("native")
            check("sparse")
            for flag in ("noise", "negative"):
                write(self.d / "case.json", dict(self.c, **{flag: True}))
                check("ngspice")
            write(self.d / "case.json", self.c)
            ask.assert_not_called()
            ask.return_value = dict(status="verified", attempt=1, wall_s=.1)
            self.assertEqual(check("ngspice")["selection"]["chosen"], "ngspice")
            self.assertEqual(read(saved), {"local": True})
            ask.side_effect = RuntimeError("offline")
            self.assertEqual(check("ngspice")["selection"]["chosen"], "ngspice")
            ask.side_effect = InterruptedError("Stopped")
            with self.assertRaises(InterruptedError):
                check("ngspice")

    def test_hybrid_expression_or_stale_cache(self):
        from automatic import finish
        from flow import finalize, run_local

        t = np.arange(1,21)*1e-6
        raw = np.r_[0.,t]
        for tag in ("ng", "fine"):
            write(self.d / (tag + ".json"), {"raw": len(raw)})
            np.savez(self.d / (tag + ".npz"), t=t, y=np.exp(-1000*t[:,None]),
                     raw_t=raw, raw_y=np.exp(-1000*raw[:,None]))
        write(self.d / "base.json", dict(fine=True))
        choice = lambda: dict(selection={"chosen": "ngspice"})
        with patch("providers.codex", return_value=dict(answer(), states=[], outputs=[{"name":"out","expr":"exp(-1000*t)"}])) as ask:
            old = self.root / "no-cache"
            r = finish(self.d, None, choice(), print, lambda: False, SOL, cache=old)
            self.assertEqual(r["selection"]["chosen"], "ngspice")
            ask.assert_not_called()
            r = finish(self.d, None, choice(), print, lambda: False, SOL)
            self.assertEqual(r["selection"]["chosen"], "sol")
            ask.assert_called_once()
        finalize(self.d)
        _, y = run_local(self.d / "model.ucmodel", self.root / "replay")
        np.testing.assert_allclose(y[:,0], np.exp(-1000*t))

    def test_dynamics_diagnostic_only(self):
        from dynamics import metrics

        t = np.arange(1536) * .001
        ref = np.stack((np.sin(60*t), np.cos(60*t)), axis=1)
        same = metrics(ref, ref, ["u","v"], .001, True)
        self.assertTrue(same["similar"])
        self.assertEqual(same["portrait_tv"], 0)
        self.assertIsNotNone(same["divergence"])
        self.assertFalse(metrics(ref, ref, ["u","v"], .001, False)["similar"])
        changed = metrics(ref*3, ref, ["u","v"], .001, True)
        self.assertFalse(changed["similar"])
        self.assertGreater(changed["wasserstein_sigma"], 1.)
        with self.assertRaises(ValueError):
            metrics(ref[:50], ref[:50], ["u","v"], .001, True)


class Circuit(CircuitFixture):
    def test_select_verified_local_route(self):
        from automatic import choose, eligible, measure

        metrics = compare(np.zeros((8, 1)), np.zeros((8, 1)), ["out"])
        row = dict(error=metrics, wall_s=.3)
        self.assertFalse(eligible(self.c, row))
        metrics["coverage"] = dict(start=0., stop=self.c["stop"], substeps=1)
        self.assertTrue(eligible(self.c, row))
        self.assertFalse(eligible(dict(self.c, nodes=["out", "missing"]), row))
        self.assertFalse(eligible(self.c, dict(row, substeps=2)))
        metrics["coverage"]["start"] = self.c["stop"] / 2
        self.assertFalse(eligible(self.c, row))
        metrics["coverage"]["start"] = 0.
        for invalid in [dict(delegated=True), dict(wall_s=float("nan")), dict(wall_s=0)]:
            self.assertFalse(eligible(self.c, dict(row, **invalid)))
        self.assertEqual(choose({}), "ngspice")
        self.assertEqual(choose({"sparse": [.2, .2, 20], "native": [.4, .4, .4]}), "sparse")
        self.assertEqual(choose({"original": [.2], "native": [.2]}), "native")
        self.assertEqual(measure(row, lambda: row, lambda r: True, lambda: False), [.3] * 3)
        with self.assertRaises(ValueError):
            measure(row, lambda: row, lambda r: False, lambda: False)
        with self.assertRaises(InterruptedError):
            measure(row, lambda: row, lambda r: True, lambda: True)

    def test_auto_never_requests_provider(self):
        from flow import process

        self.c["noise"] = True
        write(self.d / "case.json", self.c)
        write(self.d / "ng.json", dict(samples=20, solve_s=1))
        write(self.d / "ng.time.json", dict(seconds=.2))
        np.savez(self.d / "ng.npz", t=np.arange(1,21)*1e-6, y=np.zeros((20,1)))
        with (patch("flow.executable", return_value="unused"), patch("flow.expand"),
              patch("flow.reference"), patch("flow.strict_reference") as fine,
              patch("flow.native") as native, patch("flow.evaluate") as ask):
            r = process(self.d, "auto", "local", "", notify=lambda _: None)
            self.assertEqual(r["status"], "stochastic")
            self.assertEqual(read(self.d / "model.ucmodel")["route"], "ng")
            self.assertFalse(list(self.d.glob("*.ucuda.json")))
            self.assertNotIn("native_error", read(self.d / "base.json"))
            fine.assert_not_called()
            native.assert_not_called()
            ask.assert_not_called()

    def test_auto_refuses_incomplete_native_check(self):
        from automatic import local_check

        write(self.d / "base.json", dict(fine=False))
        r = local_check(self.d, None)
        self.assertEqual(r["selection"]["chosen"], "ngspice")
        self.assertEqual(r["status"], "single reference")
        self.assertFalse((self.d / "answer-1.json").exists())

    def test_native_step_preserves_original_if_not_accepted(self):
        from automatic import refine_native

        bad = compare(np.ones((8, 1)), np.zeros((8, 1)), ["out"])
        base = dict(native=dict(variables=2, wall_s=.01, error=bad))
        for name in ("ng.json", "fine.json", "ng.npz", "fine.npz", "ng.time.json"):
            (self.d / name).touch()
        (self.d / "native.bin").write_bytes(b"original")
        with patch("automatic.command", side_effect=RuntimeError("solver failed")):
            result = refine_native(self.d, None, self.c, base, lambda _: None, lambda: False)
        self.assertIn("solver failed", result["native_trials"][0]["reason"])
        self.assertEqual((self.d / "native.bin").read_bytes(), b"original")
        self.assertEqual(read(self.d / "case.json"), self.c)

    def test_verified_finer_native_step_is_saved_and_reported(self):
        from automatic import local_check
        from flow import finalize, run_local

        c = dict(self.c, verify_native=True)
        write(self.d / "case.json", c)
        y = np.zeros((20, 1))
        bad = compare(y + 1, y, c["nodes"])
        good = compare(y, y, c["nodes"])
        good["coverage"] = dict(start=0, stop=c["stop"], substeps=2)
        native = dict(variables=2, wall_s=.01, error=bad, delegated=False)
        ng = dict(samples=20, solve_s=.2)
        write(self.d / "base.json", dict(fine=True, ng=ng, native=native))
        for tag in ("ng", "fine"):
            np.savez(self.d / (tag + ".npz"), t=np.arange(1, 21)*c["h"], y=y)
            write(self.d / (tag + ".json"), ng)
        write(self.d / "ng.time.json", dict(seconds=.2))
        self.dae()

        def solve(tmp, mode, args):
            for name in ("native.bin", "native.log", "native.json", "native.time.json"):
                (tmp / name).touch()
            (tmp / "native-system.json").write_bytes((self.d / "native-system.json").read_bytes())

        fine = dict(fine=True, ng=ng, native=dict(native, error=good, substeps=2))
        with (patch("automatic.command", side_effect=solve),
              patch("automatic.benchmark_native", return_value=fine),
              patch("automatic.system", side_effect=ValueError("not reducible"))):
            result = local_check(self.d, "worker", notify=lambda _: None)
        self.assertEqual(result["selection"]["chosen"], "native")
        target = finalize(self.d)
        self.assertEqual(float(read(target)["step_h"]), c["h"] / 2)
        model = self.d / "model.ucmodel"
        self.assertEqual(read(model)["case"]["native_substeps"], 2)
        (self.d / "signals.html").touch()
        self.assertEqual(render(self.root)["checked_ucuda"], 1)
        self.assertIn('data-status="verified"', (self.root / "Report.html").read_text(encoding="utf8"))
        with patch("flow.reference", side_effect=lambda d, _: (d / "expanded.cir").write_bytes(b"changed")):
            with self.assertRaisesRegex(ValueError, "изменилась"):
                run_local(model, self.root / "changed", lambda _: None)

    def test_local_switch_and_sparse_order(self):
        from reduction import sparse_order

        self.assertEqual(sparse_order({"equations": "x+x+xx+y"}, ["x", "xx", "y"]), ["xx", "y", "x"])
        value = walk(parse("copysign(2, x)"), {"x": np.array([-3., 1.])}, False)
        np.testing.assert_equal(value, [-2., 2.])
        for expr in ("copysign(1)", "copysign(1,2,3)"):
            with self.assertRaises(ValueError):
                walk(parse(expr), {})

    @patch("providers.ollama")
    def test_elimination_and_replay(self, request):
        raw = self.dae()
        request.return_value = {"order": ["i"]}
        a = generate(self.d, "ollama-dae", "test")
        self.assertEqual(request.call_args.args[2]["properties"]["order"]["items"]["enum"], ["i"])
        self.assertEqual(Model(a, self.c, None).names, ["u"])
        self.assertEqual(walk(parse(a["states"][0]["expr"]), {"u": 2}, False), -2e6)
        self.assertEqual(walk(parse(a["outputs"][0]["expr"]), {"u": 2}, False), -2)
        self.assertEqual(generate(self.d, "ollama-dae", "test", replay=True), a)
        raw["values"]["c1"] = "2u"
        write(self.d / "native-system.json", raw)
        with self.assertRaisesRegex(ValueError, "No matching"):
            generate(self.d, "ollama-dae", "test", replay=True)
        b = generate(self.d, "reduce", "native-order")
        self.assertEqual(walk(parse(b["states"][0]["expr"]), {"u": 2}, False), -1e6)
        request.assert_called_once()

    def test_only_eliminate_algebraic_with_constant_pivot(self):
        from reduction import eliminate

        self.dae()
        for order in [["u"], ["extra"], [], "i", ["i"] * 100]:
            with self.assertRaises(ValueError):
                eliminate(self.d, order)
        for residual in ("u*i", "i*i", "sin(i)", "i-i+u", "u/i", "i**2", "i*1e-20+u"):
            self.dae(residual)
            with self.assertRaises(ValueError):
                eliminate(self.d, ["i"])
        self.dae("2*i - i/2 + u")
        a, history = eliminate(self.d, ["i", "i"])
        self.assertEqual(len(history), 1)
        self.assertEqual(walk(parse(a["outputs"][0]["expr"]), {"u": 3}, False), -2)

    def test_device_arctangent_and_negative_pivot_size(self):
        import ast
        from reduction import eliminate, tree_size

        self.dae("i + atan(u)")
        a, history = eliminate(self.d, ["i"])
        self.assertAlmostEqual(walk(parse(a["outputs"][0]["expr"]), {"u": 1}, False), -np.pi / 4)
        expr = ast.BinOp(ast.Constant(-2.0), ast.Mult(), ast.Constant(-0.0))
        self.assertEqual(tree_size(expr), len(list(ast.walk(parse(ast.unparse(expr))))))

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


class Access(CircuitFixture):
    @patch("http.client.HTTPConnection")
    def test_ollama_local_only(self, conn):
        response = conn.return_value.getresponse.return_value
        response.status = 200
        tags = {"models": [{"name": "qwen3:8b"}, {"name": "test:cloud"}, {"name": "x", "remote_host": "x"}]}
        response.read.side_effect = [
            json.dumps(t).encode()
            for t in (
                tags,
                tags,
                {"model_info": {"general.architecture": "qwen3"}},
                {"done": True, "message": {"content": json.dumps(answer())}},
            )
        ]
        self.assertEqual(models("ollama", ""), ["qwen3:8b"])
        self.assertEqual(api("ollama", "qwen3:8b", "", "local netlist"), answer())
        self.assertEqual(
            [x.args[1] for x in conn.return_value.request.call_args_list],
            ["/api/tags", "/api/tags", "/api/show", "/api/chat"],
        )
        for call in conn.call_args_list:
            self.assertEqual(call.args, ("127.0.0.1", 11434))
        for call in conn.return_value.request.call_args_list:
            self.assertNotIn("Authorization", call.args[3])
        req = json.loads(conn.return_value.request.call_args.args[2])
        self.assertFalse(req["stream"])
        self.assertIn("states", req["format"]["properties"])
        self.assertEqual(req["messages"][0]["content"], "local netlist")

    @patch("http.client.HTTPConnection")
    def test_ollama_bearer_only_in_headers(self, conn):
        self.dae()
        token = "local-test-credential"
        response = conn.return_value.getresponse.return_value
        response.status = 200
        tags = {"models": [{"name": "local:1"}]}
        for provider, result in (("ollama", answer()), ("ollama-dae", {"order": ["i"]})):
            with self.subTest(provider=provider):
                conn.reset_mock()
                response.read.side_effect = [
                    json.dumps(item).encode()
                    for item in (
                        tags,
                        tags,
                        {"model_info": {"size": 1}},
                        {"done": True, "message": {"content": json.dumps(result)}},
                    )
                ]
                self.assertEqual(models(provider, token), ["local:1"])
                a = generate(self.d, provider, "local:1", token)
                self.assertEqual(a["status"], "ok")
                self.assertEqual(generate(self.d, provider, "local:1", replay=True), a)
                calls = conn.return_value.request.call_args_list
                self.assertEqual(
                    [x.args[1] for x in calls], ["/api/tags", "/api/tags", "/api/show", "/api/chat"]
                )
                for call in calls:
                    self.assertEqual(call.args[3]["Authorization"], "Bearer " + token)
                    self.assertNotIn(token.encode(), call.args[2] or b"")
                for f in self.d.iterdir():
                    if f.is_file():
                        self.assertNotIn(token.encode(), f.read_bytes())

    @patch("http.client.HTTPConnection")
    def test_ollama_auth_errors(self, conn):
        token = "local-test-credential"
        for invalid in ("Bearer " + token, token + "\r\nX-Test: value", "x" * 4097):
            with self.assertRaises(ValueError) as err:
                models("ollama", invalid)
            self.assertNotIn(token, str(err.exception))
        conn.assert_not_called()
        response = conn.return_value.getresponse.return_value
        for status in (401, 403, 302):
            response.status = status
            with self.assertRaisesRegex(RuntimeError, str(status)) as err:
                models("ollama-dae", token)
            self.assertNotIn(token, str(err.exception))
        self.assertEqual(conn.call_count, 3)
        response.read.assert_not_called()
        response.status = 200
        response.read.return_value = (
            json.dumps({"models": [{"name": token}]}).encode().replace(b"l", b"\\u006c")
        )
        with self.assertRaises(RuntimeError) as err:
            models("ollama", token)
        self.assertNotIn(token, str(err.exception))

    def test_auto_cli_missing_result_and_offline_replay(self):
        from flow import main

        args = ["flow.py", str(self.src), "--out", str(self.root / "out")]
        with patch("flow.setup_env"), patch("flow.process") as run, patch("report.render") as render_report:
            with patch("sys.argv", args), self.assertRaises(SystemExit) as stopped:
                main()
            self.assertEqual(stopped.exception.code, 1)
            self.assertEqual(run.call_args.args[1], "auto")
            render_report.assert_called_once()
            with patch("sys.argv", args + ["--replay", str(self.d)]):
                main()
            self.assertEqual(run.call_args.args[1], "codex")
            self.assertEqual(run.call_args.args[-1], self.d)

    def test_ollama_cli_optional_prompt(self):
        from flow import main

        args = ["flow.py", str(self.src), "--provider", "ollama-dae", "--out", str(self.root / "out")]
        for flags, expected in (
            ([], ""),
            (["--ask-token"], "local-test"),
            (["--ask-token", "--replay", str(self.d)], ""),
        ):
            with (
                patch("sys.argv", args + flags),
                patch("flow.setup_env"),
                patch("flow.getpass.getpass", return_value="local-test") as ask,
                patch("flow.process") as run,
                patch("report.render"),
            ):
                main()
                self.assertEqual(ask.call_count, int(bool(expected)))
                self.assertEqual(run.call_args.args[3], expected)

    @patch("providers.ollama_request")
    def test_ollama_refuses_remote_or_missing(self, request):
        tags = {"models": [{"name": "alias"}]}
        request.side_effect = [tags, tags, {"remote_model": "cloud", "model_info": {"size": 1}}]
        for model in ["absent", "alias"]:
            with self.assertRaises(ValueError):
                api("ollama", model, "", "netlist")
        self.assertNotIn("netlist", str(request.call_args_list))

    @patch("providers.ollama_request")
    def test_ollama_incomplete_response(self, request):
        request.side_effect = [
            {"models": [{"name": "test"}]},
            {"model_info": {"size": 1}},
            {"done": True, "done_reason": "length", "message": {"content": "{}"}},
        ]
        with self.assertRaisesRegex(RuntimeError, "обрезан"):
            api("ollama", "test", "", "netlist")

    def test_unknown_symbol_diagnostic(self):
        with self.assertRaisesRegex(ValueError, "undefined name: v_missing"):
            walk(parse("v_missing + 1"), {})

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
        from panel import verify_open
        self.assertEqual(AUTH[p.v["auth"].get()], "auto")
        p.v["path"].set(str(self.src))
        p.v["token"].set("must-not-leak")
        with patch.object(p, "start") as start:
            verify_open(p)
            start.assert_called_once_with(False)
            self.assertEqual(p.v["token"].get(), "")
            p.v["path"].set(str(self.root / "suite.json"))
            verify_open(p)
            self.assertEqual(start.call_count, 1)
        for label, provider in AUTH.items():
            p.v["token"].set("example-token")
            p.v["auth"].set(label)
            p.switch()
            self.assertEqual(p.v["token"].get(), "")
            self.assertTrue(p.token.cget("show"))
            self.assertEqual(p.token.instate(["disabled"]), provider in ("codex", "hybrid", "claude", "reduce", "auto"))
            if provider == "hybrid":
                self.assertEqual(p.v["model"].get(), SOL)
                self.assertIn("неудаче", p.hint.cget("text"))
            self.assertEqual(p.model.instate(["disabled"]), provider in ("auto", "reduce"))
            if provider.startswith("ollama"):
                expected = "qwen3:8b" if provider == "ollama" else "qwen3:4b-instruct"
                self.assertEqual(p.v["model"].get(), expected)
                self.assertFalse(p.refresh.instate(["disabled"]))
                self.assertIn("127.0.0.1", p.hint.cget("text"))
                with patch("panel.models", return_value=["local:test"]) as fetch:
                    with patch.object(p, "begin", side_effect=lambda work: work()):
                        p.list_models()
                        fetch.assert_called_once_with(provider, "")
                        p.v["token"].set("local-test")
                        p.list_models()
                        fetch.assert_called_with(provider, "local-test")
                        self.assertEqual(p.v["token"].get(), "local-test")
                p.v["path"].set(str(self.src))
                p.v["folder"].set(str(self.root / "panel-out"))
                with (
                    patch("panel.messagebox.askokcancel", return_value=True) as confirm,
                    patch.object(p, "begin", side_effect=lambda work: work()),
                    patch("panel.process", return_value={"status": "verified"}) as process,
                    patch("panel.render"),
                ):
                    p.start(False)
                    self.assertNotIn("local-test", str(confirm.call_args))
                    self.assertEqual(process.call_args.args[3], "local-test")
                    self.assertEqual(p.v["token"].get(), "")
            if provider == "codex":
                self.assertEqual(p.v["model"].get(), SOL)


if __name__ == "__main__":
    unittest.main()
