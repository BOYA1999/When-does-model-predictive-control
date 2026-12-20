"""Run a deterministic end-to-end calculation using only synthetic inputs."""
import sys
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.dont_write_bytecode = True
from r5control import Risk, Restore, execute, evaluate, state
from r5plan import make, source5, stack
from grid import pw
import independent
import numpy as np


def generate():
    Path("input").mkdir()
    # Four load and four solar series. The held-out day has two unexpected changes.
    load = np.tile(np.r_[np.full(16, .3), 1., 1., np.full(6, .5)], (365, 1))
    load[56, [18, 21]] += [.1, -.1]
    demand = load.reshape(-1, 1) * [1., .91, 1.15, 1.21]
    sun = 400 * np.maximum(0, np.sin((np.arange(8760) % 24 - 6) * np.pi / 11))
    data = np.column_stack([demand, sun, sun, sun, sun])
    np.savetxt("input/profiles99.csv", data, delimiter=",", comments="",
               header="L1,L2,L3,L4,G1,G2,G3,G4")
    # Artificial radial trees, with one source branch. Loads in kW/kvar, lines in ohms.
    for n in (33, 69):
        nodes = np.tile([0., 1., 100., 40.], (n, 1))
        nodes[:, 0] = np.arange(1, n + 1)
        nodes[0, 2:] = 0
        b = np.arange(2, n + 1)
        lines = np.column_stack([1 + (b - 1) // 2, b, np.full(n-1, .07), np.full(n-1, .04)])
        np.savetxt(f"input/network{n}.txt", np.vstack([nodes, lines]), delimiter=",")


def test_grid(n):
    g = source5(n, 99)[0]
    newton = independent.Newton(n)
    restore = {k: Restore(g, k) for k in range(2, 7)}
    risk = {k: Risk(g, k) for k in range(2, 7)}
    max_error = 0.
    for mode in ("joint", "q90", "recourse"):
        rows, _ = make((n, 99, mode, [56]))
        assert len(rows) == 1 and rows[0]["safe"] >= .5
        r = state(stack(rows), 0, 1., 500)
        schedules = {}
        for policy in ("static", "lag", "risk", "first"):
            c, status, cap, free, _ = execute(g, r, policy, restore, risk)
            assert not status.any(), (n, mode, policy, status)
            if policy == "first":
                assert 0 < cap < free and c[0].sum() <= cap + 1e-6
            schedules[policy] = c.sum(axis=1)
            outcome, head = evaluate(g, r, c)
            assert outcome["electrical"] and outcome["delivery"] >= .5 - 1e-8
            assert max(outcome["terminal"], outcome["ev_error"]) < 1e-7
            assert head.max() <= r["head"].max()
            # Cross-check hourly source imports with a separate Newton AC solve.
            p = pw(r["d"] + np.vstack([-r["b"] - r["f"], c + r["h"]]))
            nodal = r["a"][:, None] * g.pq + (p + 1j * r["q"]) @ g.H
            for expected, demand in zip(head, nodal, strict=True):
                vm, residual, _, slack = newton.solve(np.r_[0j, demand], g.v0)
                assert vm.min() >= .95 and vm.max() <= 1.05 and residual < 1e-9
                max_error = max(max_error, abs(slack.real - expected))
        # At 19:00 the controller has seen the unexpected 18:00 load.
        assert schedules["lag"][1] < schedules["static"][1] - .01
    assert max_error < 1e-7
    print(f"PASS {n} nodes, 12 schedules, 96 AC checks, max mismatch {max_error:.3g} MW")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions for this check.")
    # Keep all test files isolated. The Newton reader uses a module-relative path.
    with TemporaryDirectory() as work, chdir(work), patch.object(independent, "ROOT", Path(work)):
        generate()
        for size in (33, 69):
            test_grid(size)
