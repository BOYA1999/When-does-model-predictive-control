"""Independent R4 bid replay. Run python verify_bids.py after bids.py.

No optimization or network access. Units are MW, MWh, MVAr unless specified.
Read the chronological profiles directly and reconstruct each forecast. Replay
the physical states using the independent nodal equations from verify_mpc.
"""
from pathlib import Path
from verify_mpc import Nodal
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
KEY = ["n", "y", "day"]
POL = ["frozen", "static", "lag", "perfect"]
BIDS = np.arange(50, 1001, 50, dtype=int)
TOL = {"strict": 0., "1 W": 1e-6, "1 kW": .001}
records = []


def note(group, metric, value, unit="rows"):
    records.append(dict(group=group, metric=metric, value=value, unit=unit))


def read(name):
    with np.load(OUT / (name + ".npz"), allow_pickle=False) as z:
        return dict(z)


def err(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def ac(x):
    return np.where(x >= 0., x / .97, x * .97)


def states(D, idx, p, q, forecast=False):
    """Return head profiles, voltage bounds, thermal ratios, max bus mismatch."""
    head = np.empty((len(idx), 8))
    lo, hi, line, conv = np.empty((4, len(idx)))
    mismatch = 0.
    for n in (33, 69):
        solver = Nodal(n)
        at = np.flatnonzero(D["n"][idx] == n)
        for start in range(0, len(at), 192):
            j = at[start:start + 192]
            a = D["a_hat" if forecast else "a"][idx[j]].ravel()
            P, Q = (x[j].reshape(-1, 4) for x in (p, q))
            _, v, thermal, feed, residual = solver.solve(a, P, Q)
            mismatch = max(mismatch, residual)
            head[j] = feed.reshape(-1, 8)
            lo[j] = v.reshape(len(j), -1).min(1)
            hi[j] = v.reshape(len(j), -1).max(1)
            line[j] = thermal.reshape(len(j), -1).max(1)
            util = np.hypot(P, Q) / (.4 * np.minimum(1., v[:, solver.site - 1]))
            conv[j] = util.reshape(len(j), -1).max(1)
    ok = ((lo >= .95 - 1e-7) & (hi <= 1.05 + 1e-7)
          & (line <= 1.0000001) & (conv <= 1.0000001))
    assert mismatch < 1e-7
    return head, ok, dict(vmin=lo, vmax=hi, line=line, conv=conv), mismatch


def inputs(D):
    f = pd.read_csv(OUT / "forecast.csv")
    f = f[f.group == "annual"]
    common = f.groupby(KEY)[["baseOK", "planOK"]].min().min(axis=1)
    both = common.index[common.eq(1)]
    assert len(common) == 1236 and len(both) == 1234
    ids = np.arange(len(D["n"]))
    frame = pd.DataFrame({k: D[k] for k in KEY + ["mode"]})
    assert len(frame) == 2 * len(both)
    old = f[(f.arm == 66) & f.method.isin(["joint", "oracle"])].set_index(KEY + ["method"])
    safe = .97 * (D["b"] + D["f"]).sum(2).min(1)
    assert err(safe, D["safe"]) < 1e-12
    for mode in ("joint", "oracle"):
        sub = frame[frame["mode"] == mode]
        assert sub.set_index(KEY).sort_index().index.equals(both)
        ref = old.xs(mode, level="method").reindex(pd.MultiIndex.from_frame(sub[KEY]))
        diff = err(safe[sub.index], ref.safe)
        assert diff < 1e-6
        assert np.array_equal(safe[sub.index, None] >= BIDS / 1000,
                              ref.safe.to_numpy()[:, None] >= BIDS / 1000)
        note(mode, "max floor discrepancy vs original plans", diff, "MW")
    for y in (20, 22):
        x = pd.read_csv(ROOT / "input" / f"profiles{y}.csv")
        load = x.filter(regex=r"^L\d+$").to_numpy().reshape(365, 24, -1)
        solar = x.filter(regex=r"^G\d+$").to_numpy().reshape(365, 24, -1)
        m = load.mean(2)
        a = .25 + .32 * m[:, 16:] / m[:28].max()
        s = np.stack([load[:, :, j::4].mean(2) for j in range(4)], axis=2)
        sites = .025 + .17 * s[:, 16:] / s[:28].max((0, 1))
        use = solar[:28].max((0, 1)) > 0
        pv = .0003 * solar[:, 16:, use].mean(2)[:, :, None]
        pos = np.flatnonzero(D["y"] == y)
        day = D["day"][pos] - 1
        assert day.min() >= 56 and day.max() < 365
        week = day[:, None] - np.array([7, 14, 21, 28])
        past = day[:, None] - np.arange(1, 8)
        dh = sites[week].mean(1) + .06 - pv[past].mean(1)
        actual = sites[day] + .06 - pv[day]
        info = D["mode"][pos] == "oracle"
        check = {"d": actual, "a": a[day],
                 "d_hat": np.where(info[:, None, None], actual, dh),
                 "a_hat": np.where(info[:, None], a[day], a[week].mean(1))}
        diff = max(err(D[k][pos], v) for k, v in check.items())
        assert diff < 1e-12
        note(f"C{y}", "max absolute profile/forecast error vs reconstruction", diff, "native")
    assert err(ac(D["d"]), D["base"]) < 1e-12
    head, valid, _, _ = states(D, ids, D["base"], np.zeros_like(D["q"]))
    assert valid.all() and err(head, D["head"]) < 1e-7
    note("baseline", "max head difference", err(head, D["head"]), "MW")
    reference, ok, _, _ = states(D, ids, ac(D["d_hat"]), np.zeros_like(D["q"]), True)
    assert ok.all()
    uns = np.concatenate([-D["b"] - D["f"], D["c"] + D["h"]], axis=1)
    plan, ok, _, _ = states(D, ids, ac(D["d_hat"] + uns), D["q"], True)
    excess = (plan.max(1) - reference.max(1)).max()
    note("planning", "unscaled predicted peak excess maximum", 1e6 * excess, "W")
    note("planning", "unscaled electrical failures", int((~ok).sum()))
    assert ok.all() and excess <= 1e-6
    return safe, head


def check_keys(D, U, tab, safe):
    assert len(tab) and not tab.duplicated(["i", "bid", "policy"]).any()
    for key in ("i", "bid", "policy"):
        assert np.array_equal(tab[key], U[key])
    i = U["i"]
    assert i.min() >= 0 and i.max() < len(safe)
    for k in KEY:
        assert np.array_equal(tab[k], D[k][i])
    expected = safe[:, None] >= BIDS / 1000
    assert tab.bid.isin(BIDS).all() and tab.policy.isin(POL + ["oracle"]).all()
    for p in POL + ["oracle"]:
        mask = tab.policy.eq(p).to_numpy()
        actual = np.zeros_like(expected)
        actual[i[mask], U["bid"][mask] // 50 - 1] = True
        source = D["mode"] == ("oracle" if p == "oracle" else "joint")
        assert np.array_equal(actual, expected & source[:, None])
        note(p, "all and only admitted bids", int(mask.sum()))
    assert np.isin(U["status"], [0, 1, 2]).all()
    for k, status in [("flags", 1), ("fallback", 2)]:
        assert np.array_equal(tab[k], (U["status"] == status).sum(1))
        note("all", k, int(tab[k].sum()), "solves")
    note("all", "accepted trajectories", len(i))
    note("all", "controlled AC states", len(i) * 8, "hours")
    note("all", "unaccepted bid-policy combinations", 1234 * 20 * 5 - len(i))


def replay(D, U, tab, safe, base):
    i, R = U["i"], U["bid"] / 1000.
    fraction = (R / safe[i])[:, None, None]
    assert fraction.min() > 0 and fraction.max() <= 1
    b, f, c0, h, q = (D[k][i] * fraction for k in ["b", "f", "c", "h", "q"])
    c = U["c"]
    same = tab.policy.isin(["frozen", "oracle"]).to_numpy()
    assert err(c[same], c0[same]) < 1e-12
    for u, maximum in [(b, .2), (f, .06), (h, .14), (c, .2)]:
        assert u.min() >= -1e-8 and u.max() <= maximum + 1e-8
    assert np.abs(q).max() <= .1600001 and np.abs(q[:, :2]).max() <= 1e-9
    assert err(.97 * (b + f).sum(2).min(1), R) < 1e-10
    soc = .70 + np.cumsum(np.concatenate([-b / np.sqrt(.9), c * np.sqrt(.9)], axis=1), axis=1)
    assert soc.min() >= .10 - 1e-7 and soc.max() <= 1 + 1e-7
    e = np.abs(.9 * c.sum(1) - b.sum(1)).max(1)
    v = np.abs(h.sum(1) - f.sum(1)).max(1)
    assert max(e.max(), v.max()) <= 1e-7
    note("all", "max battery energy imbalance", e.max(), "MWh")
    note("all", "max EV energy imbalance", v.max(), "MWh")
    note("all", "max terminal SOC error", err(soc[:, -1], .70), "p.u.")
    p = ac(D["d"][i] + np.concatenate([-b - f, c + h], axis=1))
    delivered = (D["base"][i, :2] - p[:, :2]).sum(2).min(1)
    assert (delivered >= R - 1e-8).all()
    head, ok, vals, mismatch = states(D, i, p, q)
    ref = base[i].max(1)
    rise = head.max(1) - ref
    note("all", "max nodal residual", mismatch, "MVA")
    note("all", "max independent head error", err(head, U["head"]), "MW")
    note("all", "max independent excess error", err(rise, tab.rise), "MW")
    assert err(head, U["head"]) < 1e-7
    vals.update(terminal=e, ev_error=v, delivery=delivered, peak=ref, real_peak=head.max(1),
                rise=rise, reallocated=.5 * abs(c - c0).sum((1, 2)), debt=c.sum((1, 2)),
                deferral=h.sum((1, 2)))
    for key, arr in vals.items():
        assert err(arr, tab[key]) < 1e-7, key
    assert tab.peak_hour.between(16, 23).all()
    assert err(head[np.arange(len(i)), tab.peak_hour.to_numpy() - 16], head.max(1)) < 1e-7
    assert np.array_equal(ok, tab.electrical) and np.array_equal(rise > .001, tab.over)
    assert np.array_equal(ok & (rise <= .001), tab.success)
    note("all", "electrical failures", int((~ok).sum()))
    for row in np.flatnonzero(ok & (rise > 0.) & (rise <= 1e-6)):
        x = tab.iloc[row]
        tag = f"{x.policy} {x.bid} kW, {x.n} buses, C{x.y}, day {x.day}"
        note("sub-watt", tag, rise[row] * 1e6, "W")
    for label, limit in TOL.items():
        passed = ok & (rise <= limit)
        reported = tab.electrical.eq(1).to_numpy() & (tab.rise.to_numpy() <= limit)
        flips = passed != reported
        note(label, "independent classification changes", int(flips.sum()))
        if flips.any():
            assert limit == 0 and np.maximum(abs(rise[flips]), abs(tab.rise.to_numpy()[flips])).max() < 1e-6
            print("Sub-watt numerical changes at zero", tab.loc[flips, KEY + ["bid", "policy", "rise"]])
        for pol in POL + ["oracle"]:
            where = tab.policy.eq(pol).to_numpy()
            note(pol, f"{label} passes", int(passed[where].sum()))
            if limit == 0:
                note(pol, "electrical failures", int((where & ~ok).sum()))
                note(pol, "electrical failures with no new peak", int((where & ~ok & (rise <= 0)).sum()))
                note(pol, "positive peak rises no larger than 1 W", int((where & (rise > 0) & (rise <= 1e-6)).sum()))
            # Count adjacent reversals without imposing monotonicity on successful bids.
            order = np.lexsort((U["bid"][where], i[where]))
            win, case = passed[where][order], i[where][order]
            reverse = (~win[:-1]) & win[1:] & (case[:-1] == case[1:])
            note(pol, f"{label} failed bid followed by higher passing bid", int(reverse.sum()), "pairs")
    return rise, ok


def archive(tab, rise, ok):
    old = pd.read_csv(OUT / "mpc.csv")
    old = old[(old.method == "joint") & old.policy.isin(POL)].copy()
    old["bid"] = (old.request * 1000).round().astype(int)
    keys = KEY + ["bid", "policy"]
    new = tab[tab.bid.isin([300, 500]) & tab.policy.isin(POL)].copy()
    new["nodal_rise"], new["nodal_ok"] = rise[new.index], ok[new.index]
    z = new.merge(old, on=keys, validate="one_to_one", suffixes=("", "_old"))
    assert len(z) == len(new) == len(old) == (987 + 635) * 4
    assert err(z.delivery, z.delivery_old) < 1e-7
    assert (z.nodal_ok == z.electrical_old).all()
    for bid, part in z.groupby("bid"):
        name = f"R3 {bid} kW"
        note(name, "matched trajectories", len(part))
        note(name, "max absolute peak difference", err(part.nodal_rise, part.rise_old) * 1e6, "W")
        for label, limit in TOL.items():
            flips = part.nodal_ok & ((part.nodal_rise <= limit) != (part.rise_old <= limit))
            note(name, f"{label} changed classifications", int(flips.sum()))
            if flips.any():
                print("R3 classification changes", label, part.loc[flips, keys + ["nodal_rise", "rise_old"]])
                gap = part.loc[flips, ["nodal_rise", "rise_old"]] - limit
                assert gap.abs().max().max() < 1e-6


def main():
    D = read("bid_plans")
    safe, base = inputs(D)
    U = read("bid_controls")
    tab = pd.read_csv(OUT / "bid_outcomes.csv")
    check_keys(D, U, tab, safe)
    rise, ok = replay(D, U, tab, safe, base)
    archive(tab, rise, ok)
    checks = pd.DataFrame(records)
    checks.to_csv(OUT / "bid_checks.csv", index=False)
    print(checks.to_string(index=False))


if __name__ == "__main__":
    main()
