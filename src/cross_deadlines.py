"""Second-solver subset: fit the same conic programs with ECOS.

This checks the raw model capacity variable F, before clipping/replay.
Sample every eligible day with day % 29 == 1 and all eligible
CLARABEL optimal_inaccurate cases for the deadline configurations.
"""
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from experiment import scenarios
from model import Grid, Model, get, pw, cp, pd, np


BASE = Path(__file__).resolve().parent


def process(group):
    (n, y, arm, kw), frame = group
    kwargs = dict(H=6,peak=0,batt=kw/1000)
    g = Grid(n, rating=kwargs.pop('rating', 1.))
    m = Model(g, **kwargs)
    constraints=list(m.problem.constraints)
    if arm.startswith('B3'):constraints+=[m.c[3:]==0]
    if arm.endswith('E3'):constraints+=[m.h[3:]==0]
    m.problem=cp.Problem(m.problem.objective,constraints)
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
        rows.append((n, y, day, arm,kw, int(row.inaccurate), int(day % 29 == 1),
                     row.Fmodel, val, status, diff, abs(diff)))
    return rows


def main():
    os.chdir(BASE)
    peak=pd.read_csv('results/daily.csv').query('arm=="neutral"')[['n','y','day','peak0']]
    source=pd.concat([pd.read_csv('results/deadlines.csv').assign(kw=200),pd.read_csv('results/equal.csv')]).merge(peak,on=['n','y','day']).assign(eligible=1,start=16)
    subset = source[source.arm.notna() & (source.eligible == 1) &
                    ((source.inaccurate == 1) | (source.day % 29 == 1))]
    assert not subset.duplicated(['n', 'y', 'arm', 'day', 'kw']).any()
    groups = list(subset.groupby(['n', 'y', 'arm','kw']))
    assert len(groups)==28
    groups.sort(key=lambda pair: len(pair[1]) * pair[0][0], reverse=True)
    print('Selected', len(subset), 'including', int(subset.inaccurate.sum()),
          'flagged by CLARABEL', flush=True)
    with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS', '2'))) as pool:
        rows = [row for batch in pool.map(process, groups) for row in batch]
    df = pd.DataFrame(rows, columns=[
        'n', 'y', 'day', 'arm','kw', 'inaccurate', 'periodic', 'Fmodel',
        'F_ecos', 'ecos_status', 'delta_mw', 'abs_delta_mw'])
    df.sort_values(['n', 'y', 'arm', 'day', 'kw']).to_csv('results/cross_deadlines.csv',
                                                   index=False)
    print(df.groupby(['inaccurate', 'ecos_status']).abs_delta_mw.agg(
        ['size', 'count', 'median', 'max']))
    print('Absolute differences in kW:')
    print((1e3 * df.abs_delta_mw).quantile([0.5, 0.95, 0.99, 1.0]))
    print(df.nlargest(4, 'abs_delta_mw').to_string(index=False))


if __name__ == '__main__':
    main()
