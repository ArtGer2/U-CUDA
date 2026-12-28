"""Arithmetic model interchange. Rebuild the syntax tree. No exec, eval or source templates from a model."""

import ast
import math
import operator
import re

import numpy as np

from cases import write

FUNCS = {
    "exp": np.exp,
    "sin": np.sin,
    "cos": np.cos,
    "abs": np.abs,
    "sqrt": np.sqrt,
    "log": np.log,
    "floor": np.floor,
    "tanh": np.tanh,
    "atan": np.arctan,
    "copysign": np.copysign,
    "min": np.minimum,
    "max": np.maximum,
}
OPS = {
    ast.Add: ("+", operator.add),
    ast.Sub: ("-", operator.sub),
    ast.Mult: ("*", operator.mul),
    ast.Div: ("/", operator.truediv),
    ast.Pow: ("^", operator.pow),
}


def scalar(v):
    if (
        type(v) not in (int, float)
        or not math.isfinite(v)
        or abs(v) > 1.0e100
        or (v != 0 and abs(v) < 1e-100)
    ):
        raise ValueError("bad numerical constant")
    return float(v)


def parse(text):
    if type(text) != str or len(text) > 4000:
        raise ValueError("invalid expression size")
    root = ast.parse(text.strip(), mode="eval").body
    if sum(1 for _ in ast.walk(root)) > 550:
        raise ValueError("oversized expression")
    return root


def walk(node, env, render=True, depth=0):
    if depth > 64:
        raise ValueError("depth limit")

    def child(n):
        return walk(n, env, render, depth + 1)

    if isinstance(node, ast.Constant):
        v = scalar(node.value)
        return np.format_float_positional(v, trim="-") if render else v
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError("undefined name: " + node.id[:60])
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        a = child(node.operand)
        if isinstance(node.op, ast.UAdd):
            return a
        return "(-" + a + ")" if render else -a
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        op, fn = OPS[type(node.op)]
        a, b = child(node.left), child(node.right)
        return "(" + a + op + b + ")" if render else fn(a, b)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in FUNCS
        and not node.keywords
    ):
        name = node.func.id
        args = [child(a) for a in node.args]
        if name == "copysign":
            if len(args) != 2:
                raise ValueError("wrong function arity")
            return "copysign(" + ",".join(args) + ")" if render else np.copysign(*args)
        if name in ("min", "max") and len(args) >= 2:
            x = args[0]
            for y in args[1:]:
                x = name + "(" + x + "," + y + ")" if render else FUNCS[name](x, y)
            return x
        if name in ("min", "max") or len(args) != 1:
            raise ValueError("wrong function arity")
        return name + "(" + ",".join(args) + ")" if render else FUNCS[name](*args)
    raise ValueError("Unsupported operator, function or undefined name")


class Model:
    def __init__(self, a, c, folder):
        if a["status"] != "ok":
            raise ValueError(a["reason"][:450])
        diff = a["states"]
        alg = a["algebraic"]
        items = diff + alg
        self.names = [v["name"] for v in items]
        self.size = len(items)
        if len(set(self.names)) != self.size:
            raise ValueError(
                "duplicate variables: "
                + ", ".join(n for n in set(self.names) if self.names.count(n) > 1)[:120]
            )
        if self.size > 96 or (diff and not c["h"]):
            raise ValueError("exceeds 96 unknowns or transient states in AC")
        for n in self.names:
            if (
                type(n) != str
                or not re.fullmatch("[a-z][a-z0-9_]{0,40}", n)
                or n in {*FUNCS, "t", "pi"}
                or (not c["h"] and n == "s")
            ):
                raise ValueError("invalid or reserved name")
        symbols = {k: "q" + str(i) for i, k in enumerate(self.names)}
        ids = list(symbols.values())
        symbols.update(pi="3.141592653589793")
        symbols.update({"t": "t"} if c["h"] else {"s": "s"})
        eq = []
        initial = {}
        for i, v in enumerate(items):
            initial[ids[i]] = scalar(v["initial"])
            eq.append((ids[i] + "'" if i < len(diff) else "0") + " = " + walk(parse(v["expr"]), symbols))
        if sum(map(len, eq)) > 48000:
            raise ValueError("equation limit")
        outs = {z["name"].lower(): parse(z["expr"]) for z in a["outputs"]}
        if set(outs) != set(c["nodes"]) or len(outs) != len(a["outputs"]):
            raise ValueError("outputs must match probes")
        self.outputs = [outs[n] for n in c["nodes"]]
        rendered = [walk(n, symbols) for n in self.outputs]
        config = {
            "equations": "\n".join(eq),
            "initial": initial,
            "vars": ",".join(ids[: len(diff)]),
            "alg": ",".join(ids[len(diff) :]),
            "outputs": dict(zip(c["nodes"], rendered)),
            "analysis": "tran" if c["h"] else "ac",
            "substeps": c.get("substeps", 1),
        }
        if folder is not None:
            write(folder / "system.json", config)
        self.nx = len(diff)
        self.algebraic = [parse(z["expr"]) for z in alg]
        self.guess = [scalar(z["initial"]) for z in alg]

        self.assignments = self._ordered() if c["h"] else []

    def _ordered(self):
        # Resolve explicit assignments independently of the order returned by the model.
        if self.nx or not self.algebraic:
            return []
        pending = {}
        for name, eq in zip(self.names, self.algebraic):
            if not isinstance(eq, ast.BinOp) or not isinstance(eq.op, ast.Sub):
                return []
            if isinstance(eq.left, ast.Name) and eq.left.id == name:
                rhs = eq.right
            elif isinstance(eq.right, ast.Name) and eq.right.id == name:
                rhs = eq.left
            else:
                return []
            pending[name] = (
                rhs,
                {n.id for n in ast.walk(rhs) if isinstance(n, ast.Name)} & set(self.names),
            )
        plan = []
        while pending:
            ready = [k for k, (_, deps) in pending.items() if not deps.intersection(pending)]
            if not ready:
                return []
            for name in ready:
                plan.append((name, pending.pop(name)[0]))
        return plan

    def direct(self, t):
        env = {"pi": math.pi, "t": t}
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            for name, tree in self.assignments:
                env[name] = walk(tree, env, False)
            raw = np.stack([np.broadcast_to(env[n], t.shape) for n in self.names], axis=1)
            if not np.isfinite(raw).all():
                raise ValueError("nonfinite algebraic state")
        return self.observe(t, raw, False)

    def observe(self, t, raw, ac):
        env = {"pi": math.pi}
        if ac:
            env["s"] = 2j * math.pi * t
        else:
            env["t"] = t
        if self.size:
            env.update(zip(self.names, raw.T))
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            v = np.stack(
                [np.broadcast_to(walk(tree, env, False), t.shape) for tree in self.outputs], axis=1
            )
        if not ac and np.iscomplexobj(v):
            raise ValueError("complex transient")
        if not np.isfinite(v).all():
            raise ValueError("bad observable")
        return v

    def ac(self, t):
        """Solve an arbitrary square complex residual system at the requested frequencies."""
        if not self.size:
            return self.observe(t, None, True)
        if len(t) * self.size**2 > 10000000:
            raise ValueError("AC system too large")
        env = {"s": 2j * math.pi * t, "pi": math.pi}

        def residual(q):
            env.update(zip(self.names, q.T))
            return np.stack(
                [np.broadcast_to(walk(eq, env, False), t.shape) for eq in self.algebraic], axis=1
            )

        x = np.tile(self.guess, (len(t), 1)).astype(complex)
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            for it in range(24):
                r = residual(x)
                jac = []
                for j in range(self.size):
                    h = np.maximum(1.0, np.abs(x[:, j])) * 1e-6
                    xp = x.copy()
                    xm = x.copy()
                    xp[:, j] += h
                    xm[:, j] -= h
                    jac.append((residual(xp) - residual(xm)) / (2 * h[:, None]))
                J = np.stack(jac, axis=2)
                dx = np.linalg.solve(J, r[..., None])[..., 0]
                x -= dx
                if np.all(np.abs(dx) < 1.0e-10 * (1 + np.abs(x))) and np.all(abs(residual(x)) < 1e-8):
                    return self.observe(t, x, True)
            raise ValueError("no AC convergence")
