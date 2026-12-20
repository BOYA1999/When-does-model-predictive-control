"""Compute strict-service comparisons using paired calendar resamples."""
from pathlib import Path

import numpy as np
import pandas as pd


RESULTS = Path("results")
KEY = ["y", "day", "n"]
BATTERY = ["frozen", "static", "lag", "perfect"]
ALL = BATTERY + ["oracle"]
DRAW_COUNT = 10_000


def load(name):
    return pd.read_csv(RESULTS / (name + ".csv"), low_memory=False)


def outcome(rows, bid=500, tolerance_w=0):
    """Peak changes and delivered powers are recorded in MW."""
    assert (rows.delivery >= bid / 1000 - 1e-8).all()
    assert (rows[["terminal", "ev_error"]].abs() < 1e-7).all().all()
    return ((rows.electrical == 1) & (rows.rise <= tolerance_w / 1e6)).astype(int)


def paired_draws(values):
    """Sum paired results by date, then sample 45 seven-day blocks per series.

    Trim each replicate to 309 dates. The sample size column counts only
    eligible feeder-days and can vary across replicates.
    """
    daily = values.groupby(level=["y", "day"]).sum()
    sums = np.zeros((DRAW_COUNT, values.shape[1]))
    for y in daily.index.get_level_values("y").unique():
        series = daily.loc[y].reindex(range(57, 366), fill_value=0).to_numpy()
        rng = np.random.default_rng(310700 + int(y))
        starts = rng.integers(0, 303, size=(DRAW_COUNT, 45))
        for i in range(0, DRAW_COUNT, 250):
            idx = starts[i:i+250, :, None] + np.arange(7)
            idx = idx.reshape(len(idx), -1)[:, :309]
            sums[i:i+len(idx)] += series[idx].sum(axis=1)
    return pd.DataFrame(sums, columns=values.columns)


def estimate(total, draws, ref, test, denominator="N", multiplier=500):
    """Return the estimate and paired 2.5th and 97.5th percentiles."""
    def ratio(x):
        base = x.N if denominator == "N" else x[denominator] - x[ref]
        assert np.all(base > 0)
        return multiplier * (x[test] - x[ref]) / base
    return np.r_[ratio(total), np.quantile(ratio(draws), [.025, .975])]


def policy_calendar(prefix):
    plan = load(prefix + "_plans").pivot(index=KEY, columns="admit", values="safe").sort_index()
    rows = load(prefix + "_outcomes").query("amp == 1 and bid == 500").copy()
    rows["ok"] = outcome(rows)
    np.testing.assert_array_equal(rows.ok, rows.strict)
    scores = rows.pivot(index=KEY, columns=["admit", "policy"], values="ok")
    assert scores.index.difference(plan.index).empty
    scores = scores.reindex(plan.index)
    for method, policy in scores:
        np.testing.assert_array_equal(scores[method, policy].notna(), plan[method] >= .5)
    result = pd.DataFrame(index=plan.index)
    for label, method, policy in [("US", "joint", "static"), ("UM", "joint", "lag"),
                                  ("QR", "q90", "risk"), ("QH", "q90", "first"),
                                  ("SR", "recourse", "risk"), ("SH", "recourse", "first")]:
        result[label] = scores[method, policy]
    return result


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    calendar = policy_calendar("r5")
    rows = load("bid_outcomes")
    rows = rows.loc[rows.bid.eq(500)].copy()
    rows["met"] = outcome(rows)
    events = rows.pivot(index=KEY, columns="policy", values="met")[ALL]
    assert events.index.difference(calendar.index).empty
    events = events.reindex(calendar.index)
    accepted = events.static.notna()
    oracle = events.oracle.notna()
    for name in BATTERY:
        assert events[name].notna().equals(accepted)
    np.testing.assert_array_equal(calendar[["US", "UM"]].values, events[["static", "lag"]].values)
    paired = calendar.join(events).fillna(0).astype(int).assign(N=1)
    total = paired.sum()
    draws = paired_draws(paired)
    print("Eligible", len(paired), "joint accepted", int(accepted.sum()),
          "foresight accepted", int(oracle.sum()), "shared", int((accepted & oracle).sum()))
    print("Successful calls", total[ALL].to_dict())
    print("Joint-only successes with static, lag or recovery foresight",
          paired.loc[accepted & ~oracle, ["static", "lag", "perfect"]].sum().to_dict())
    print("Rescued", int((paired.lag > paired.static).sum()),
          "lost", int((paired.lag < paired.static).sum()))
    records = []
    for ref in ("static", "frozen"):
        for denominator in ("N", "perfect", "oracle"):
            scale = 500 if denominator == "N" else 100
            point, lo, hi = estimate(total, draws, ref, "lag", denominator, scale)
            unit = "kW" if denominator == "N" else "%"
            print(f"lag vs {ref}, {denominator}: {point:.4f} {unit} [{lo:.4f}, {hi:.4f}]")
            records.append(dict(reference=ref, denominator=denominator, unit=unit,
                                estimate=point, lower=lo, upper=hi))
    pd.DataFrame(records).to_csv(RESULTS / "comparison.csv", index=False)


if __name__ == "__main__":
    main()
