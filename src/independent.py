"""Independent AC check by rectangular Newton iteration, with a flat start.

Run python independent.py on results/check_inputs.csv, or add --base to
print the original unloaded-by-PEDF benchmark solutions at V1 = 1 p.u.
Series branches only. Positive nodal demand means consumption. All powers
are three-phase totals in MW and MVAr (1 MVA base, 12.66 kV line to line).
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.sparse import bmat, csc_matrix, diags
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parent


class Newton:
    def __init__(self, n):
        raw = np.loadtxt(ROOT / "input" / f"network{n}.txt", delimiter=",",
                         encoding="utf-8-sig")
        if raw.shape != (2*n-1, 4) or not np.array_equal(raw[:n, 0], np.arange(1, n+1)):
            raise ValueError(f"Bad network table for n={n}")
        self.demand = (raw[:n, 2] + 1j*raw[:n, 3]) / 1000.
        lines = raw[n:]
        i, j = lines[:, :2].astype(int).T - 1
        m = n - 1
        a = csc_matrix((np.r_[np.ones(m), -np.ones(m)],
                        (np.tile(np.arange(m), 2), np.r_[i, j])), shape=(m, n))
        y = 12.66**2 / (lines[:, 2] + 1j*lines[:, 3])
        self.Y = (a.T @ diags(y) @ a).tocsc()
        # Evaluate currents as A' diag(y) A V to reduce cancellation.
        self.a = a
        self.y = y
        ypq = self.Y[1:, 1:]
        self.linear = bmat([[ypq.real, -ypq.imag], [ypq.imag, ypq.real]],
                           format="csc")

    def solve(self, demand, vs):
        """Solve non-slack equations YV + conj(S_d / V) = 0 in rectangular form."""
        m = len(demand) - 1
        v = np.full(m+1, vs, dtype=complex)
        for step in range(21):
            currents = self.a.T @ (self.y * (self.a @ v))
            mis = currents[1:] + np.conj(demand[1:] / v[1:])
            residual = np.max(np.abs(v[1:] * np.conj(currents[1:]) + demand[1:]))
            if residual < 1e-10:
                supplied = v[0]*currents[0].conjugate() + demand[0]
                return np.abs(v), residual, step, supplied
            # Differential of the constant-power term is -conj(S_d/V^2) conj(dV).
            c = np.conj(demand[1:] / v[1:]**2)
            correction = diags([-c.imag, np.r_[-c.real, c.real], -c.imag],
                               [-m, 0, m], shape=(2*m, 2*m), format="csc")
            dx = spsolve(self.linear + correction, -np.r_[mis.real, mis.imag])
            v[1:] += dx[:m] + 1j*dx[m:]
        raise RuntimeError(f"Newton failed, residual {residual:g} MVA")


def check(data):
    cache = {}
    rows = []
    keys = ["n", "case_id", "hour"]
    numeric = ["n", "bus", "pmw", "qmvar", "vslack", "vm_ref"]
    if data.empty or data[keys].isnull().values.any() or not np.isfinite(data[numeric]).all().all():
        raise ValueError("Missing or non-finite inputs")
    for (n, case, hour), g in data.sort_values("bus").groupby(keys, sort=False):
        if not np.array_equal(g.bus, np.arange(1, n+1)) or g.vslack.nunique() != 1:
            raise ValueError(f"Incomplete or duplicate state {n}, {case}, {hour}")
        if n not in cache:
            cache[n] = Newton(n)
        demand = g.pmw.to_numpy() + 1j*g.qmvar.to_numpy()
        vm, resid, step, s = cache[n].solve(demand, g.vslack.iloc[0])
        err = np.abs(vm - g.vm_ref.to_numpy())
        rows.append((n, case, hour, step, vm.min(), vm.max(), err.max(),
                     resid, s.real, s.imag, s.real - demand.real.sum()))
    return pd.DataFrame(rows, columns=keys + [
        "nr_iterations", "vmin_pu", "vmax_pu", "max_vm_error_pu",
        "max_balance_residual_mva", "slack_mw", "slack_mvar", "loss_mw"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", action="store_true")
    if parser.parse_args().base:
        for size in (33, 69):
            grid = Newton(size)
            voltage, residual, steps, supply = grid.solve(grid.demand, 1.)
            print(f"{size} buses, {steps} iterations, min V {voltage.min():.9f} pu "
                  f"at bus {voltage.argmin()+1}, loss {(supply-grid.demand.sum()).real*1e3:.6f} kW, "
                  f"max PQ residual {residual:.4g} MVA")
    else:
        results = ROOT / "results"
        raw = pd.read_csv(results / "check_inputs.csv", dtype={"case_id": str},
                          keep_default_na=False)
        out = check(raw)
        out.to_csv(results / "independent.csv", index=False)
        print(out.groupby("n").agg(states=("case_id", "size"),
                                   max_vm_error_pu=("max_vm_error_pu", "max"),
                                   max_balance_residual_mva=("max_balance_residual_mva", "max")))
        if out.max_vm_error_pu.max() > 1e-7:
            raise RuntimeError("Voltage error exceeds 1e-7 pu")
