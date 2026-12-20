"""Second-solver subset: fit the same conic programs with ECOS.

This checks the raw model capacity variable F, before clipping/replay.
Sample every eligible day with day % 29 == 1 and all eligible
CLARABEL optimal_inaccurate cases for the 12 listed configurations.
"""
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from experiment import scenarios
from model import Grid, Model, get, pw, cp, pd, np

ARMS = ('neutral', 'n6', 'restore', 'call', 'unity', 'n4', 'wire',
        'larger', 'nS', 'nWire', 'aligned', 'alignedFree')
BASE = Path(__file__).resolve().parent


def process(group):
    (n, y, arm), frame = group
    kwargs = scenarios[arm].copy()
    g = Grid(n, rating=kwargs.pop('rating', 1.))
    m = Model(g, **kwargs)
    a, d = get(y, 16, 8)
    rows = []
    for row in frame.itertuples(index=False):
        day = int(row.day)
        j = day - 1
        h = int(row.start) - 16
        w = slice(h, h + m.A + m.H)
        m.a.value = a[j, w, None]
        m.d.value = d[j, w]
        m.pbase.value = pw(m.d.value[:m.A], m.eta).sum(axis=1)
        if m.peak is not None:
            m.cap.value = row.peak0 + m.peak
        try:
            m.problem.solve(solver=cp.ECOS, warm_start=False, abstol=1e-8,
                            reltol=1e-8, feastol=1e-8, max_iters=220)
            status = m.problem.status
            val = float(m.F.value) if m.F.value is not None else np.nan
        except cp.SolverError:
            status, val = 'solver_error', np.nan
        diff = val - row.Fmodel
        rows.append((n, y, day, arm, int(row.inaccurate), int(day % 29 == 1),
                     row.Fmodel, val, status, diff, abs(diff)))
    return rows


def main():
    os.chdir(BASE)
    source = pd.read_csv('results/daily.csv')
    subset = source[source.arm.isin(ARMS) & (source.eligible == 1) &
                    ((source.inaccurate == 1) | (source.day % 29 == 1))]
    assert not subset.duplicated(['n', 'y', 'arm', 'day']).any()
    groups = list(subset.groupby(['n', 'y', 'arm']))
    assert len(groups) == 4 * len(ARMS)
    groups.sort(key=lambda pair: len(pair[1]) * pair[0][0], reverse=True)
    print('Selected', len(subset), 'including', int(subset.inaccurate.sum()),
          'flagged by CLARABEL', flush=True)
    with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS', '2'))) as pool:
        rows = [row for batch in pool.map(process, groups) for row in batch]
    df = pd.DataFrame(rows, columns=[
        'n', 'y', 'day', 'arm', 'inaccurate', 'periodic', 'Fmodel',
        'F_ecos', 'ecos_status', 'delta_mw', 'abs_delta_mw'])
    df.sort_values(['n', 'y', 'arm', 'day']).to_csv('results/cross_solver.csv',
                                                   index=False)
    print(df.groupby(['inaccurate', 'ecos_status']).abs_delta_mw.agg(
        ['size', 'count', 'median', 'max']))
    print('Absolute differences in kW:')
    print((1e3 * df.abs_delta_mw).quantile([0.5, 0.95, 0.99, 1.0]))
    print(df.nlargest(4, 'abs_delta_mw').to_string(index=False))


if __name__ == '__main__':
    main()
