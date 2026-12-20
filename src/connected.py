"""Aggregate recovery limited to spare energy of plugged-in cars in each hour.

Run python connected.py [--ecos] [Caltech_path JPL_path JPL_holdout_path].
Supply authorized local directories to regenerate input/connected.npy or use a prepared
240 x 6 x 4 array. All powers are MW averaged over a one-hour interval.
Same-building transfers across sessions are deliberately allowed. No driver
service guarantee follows from feasibility in this counterfactual.
"""
import argparse
import os
from pathlib import Path
from ev import PerCar, Grid, background, baseflow, S, U, cp, np, pd, cf, OUT
from sessions import load, calendar


def extract(paths):
    data, _ = load(paths)
    days = pd.read_csv('input/ev_days.csv')
    with np.load('input/ev_aggregate.npz') as inp:
        ref = inp['reference']
    spare = []
    for i, (key, group, p, u, _, _) in enumerate(calendar(data)):
        assert key == tuple(days.loc[i, ['site', 'date', 'ref']])
        def aggregate(x):
            return np.stack([x[group == k].sum(0) for k in range(4)], axis=1) / 1000.
        np.testing.assert_allclose(aggregate(p), ref[i], atol=1e-12, rtol=0)
        # u already excludes each car's own reference within its connection
        # interval. Include even cars arriving only after the two-hour call.
        spare.append(aggregate(u))
    spare = np.stack(spare)
    assert spare.shape == (len(days), 6, 4) == (240, 6, 4)
    assert np.isfinite(spare).all() and spare.min() >= 0
    # Reference + spare is connector-time, independent of reference choice.
    total = spare + ref[:, 2:]
    np.testing.assert_allclose(total[::2], total[1::2], rtol=0, atol=1e-12)
    np.save('input/connected.npy', spare)


class Connected(PerCar):
    def __init__(self, g, arm):
        super().__init__(g, 'pool' + arm[-2:])
        self.spare = cp.Parameter((6, 4), nonneg=True)
        self.problem = cp.Problem(self.problem.objective,
                                  [*self.problem.constraints, self.h <= self.spare])


def task(job):
    n, y, arm, ecos = job
    grid = Grid(n)
    model = Connected(grid, arm)
    probe = None
    days = pd.read_csv('input/ev_days.csv')
    spare = np.load('input/connected.npy')
    assert spare.shape == (len(days), 6, 4)
    with np.load('input/ev_aggregate.npz') as data:
        ref, cuts = data['reference'], data['capacity']
    rows = []
    for k, r in days.iterrows():
        day, a, d = background(y, r.date)
        d += ref[k]
        ok, head = baseflow(grid, a, d)
        assert ok
        model.evR.value, model.spare.value = ref[k], spare[k]
        z = model.solve(a, d, head.max())
        _, _, _, _, _, s, loss = model.replay
        b, c, f, h = (var.value for var in (model.b, model.c, model.f, model.h))
        # cut_err diagnoses the deliberately omitted session constraints.
        # It is excluded from the connected-pool feasibility residual.
        residual = max(0., z['balance'], (f-ref[k,:2]).max(), (h-spare[k]).max(),
                       (h+ref[k,2:]-.2).max(), c[3:].max(),
                       h[3:].max() if arm[-1]=='3' else 0.)
        row = dict(n=n, y=y, idx=k, day=day+1, site=r.site, date=r.date,
                   ref=r.ref, arm=arm, eligible=int(ok), peak0=head.max(), **z,
                   peak_delta=(s.real.sum(axis=1)+loss).max()-head.max(),
                   cut_err=(U@h-(1-S)@f-cuts[k]).max(), late_b=c[3:].sum(),
                   late_h=h[3:].sum(), pool_err=residual,
                   spare_err=max(0., (h-spare[k]).max()),
                   ecos_status='not_run', F_ecos=np.nan, ecos_delta_MW=np.nan)
        if ecos and row['inaccurate']:
            # A separate model avoids perturbing CLARABEL's warm-start history.
            if probe is None:
                probe = Connected(grid, arm)
            for name in ('a', 'd', 'cap', 'pbase', 'evR', 'spare'):
                getattr(probe, name).value = getattr(model, name).value
            try:
                probe.problem.solve(solver=cp.ECOS, warm_start=False,
                                    abstol=1e-8, reltol=1e-8, feastol=1e-8,
                                    max_iters=240)
                row['ecos_status'] = probe.problem.status
                if probe.F.value is not None:
                    row['F_ecos'] = float(probe.F.value)
                    row['ecos_delta_MW'] = row['F_ecos'] - row['Fmodel']
            except cp.SolverError:
                row['ecos_status'] = 'solver_error'
        rows.append(row)
    return rows


def report(df):
    original = pd.read_csv(OUT/'ev_outcomes.csv', dtype={'arm':str})
    key = ['site', 'ref', 'n', 'y', 'idx']
    combined = pd.concat([original, df], ignore_index=True)
    w = combined.pivot(index=key, columns='arm', values='F')
    assert len(w) == len(df)//2 and w.notna().all().all()
    gains = pd.DataFrame({name: 1000*(w[prefix+'36']-w[prefix+'33'])
                          for name, prefix in [('session',''), ('connected','connected'),
                                               ('pooled','pool')]})
    print('EV-only gain in kW with battery deadline fixed at 21:00')
    print(gains.groupby(['site','ref']).mean().to_string())
    print(gains.mean().to_string())
    print(df.groupby('arm').agg(N=('F','size'), flagged=('inaccurate','sum'),
          max_pool_err=('pool_err','max'), max_peak_delta=('peak_delta','max'),
          session_violations=('cut_err',lambda x: (x>1e-6).sum())).to_string())
    print(df[['balance','spare_err','pool_err','peak_delta','a_line','r_line',
              'a_conv','r_conv','a_vmin','r_vmin','a_vmax','r_vmax',
              'gap','primal','dual']].agg(['min','max']).T.to_string())
    flagged = df[df.inaccurate==1]
    print(flagged.ecos_status.value_counts().to_string())
    print('Maximum absolute ECOS F discrepancy, kW:',
          1000*flagged.ecos_delta_MW.abs().max())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ecos', action='store_true',
                        help='cross-check every CLARABEL optimal_inaccurate model with ECOS')
    parser.add_argument('paths', nargs='*', type=Path)
    args = parser.parse_args()
    paths = [p.resolve() for p in args.paths]
    os.chdir(Path(__file__).resolve().parent)
    if paths:
        extract(paths)
    jobs = [(n,y,arm,args.ecos) for n in [69,33] for y in [20,22]
            for arm in ['connected33','connected36']]
    out = []
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS','8'))) as pool:
        futures = {pool.submit(task, job):job for job in jobs}
        for fut in cf.as_completed(futures):
            out.extend(fut.result())
            print(len(out), 'schedules completed', flush=True)
    df = pd.DataFrame(out).sort_values(['n','y','idx','arm'])
    assert len(df) == len(jobs)*len(pd.read_csv("input/ev_days.csv"))
    df.to_csv(OUT/'connected.csv', index=False)
    report(df)
