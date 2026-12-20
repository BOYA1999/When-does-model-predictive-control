"""Disaggregate hourly EV transfers to individual plugged sessions by max flow.

Run from the working directory with the same three input directories as sessions.py.
Add --self-test to exercise synthetic flow tests plus every site's day and building
without reading any scheduled controls or writing any results. Full run expects
results/ev_controls.npz and writes results/ev_audit.csv. Only aggregate results
leave memory. Units throughout are kWh for an hourly interval.
"""
from collections import deque
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sessions import load, calendar, TZ

EPS = 1e-12
TOL = 1e-4  # 0.1 Wh at each building. Report the residual itself regardless.


def flow(b, c, f, h):
    """Return actual reductions and restoration per vehicle, without cut constraints.

    Layers are source -> call hours -> individual sessions -> recovery hours
    -> sink. Reverse residual arcs allow reassignment of earlier allocations.
    A vehicle is a transshipment node, so all shifted energy stays with it.
    """
    n = len(b)
    sink = n + 9
    graph = [[] for _ in range(sink + 1)]

    def arc(i, j, cap):
        forward = [j, len(graph[j]), float(cap)]
        reverse = [i, len(graph[i]), 0.]
        graph[i].append(forward)
        graph[j].append(reverse)
        return reverse

    for t in range(2):
        arc(0, 1+t, f[t])
    for t in range(6):
        arc(n+3+t, sink, h[t])
    references = []
    for j in np.flatnonzero((b.sum(1)>EPS) & (c.sum(1)>EPS)):
        for t in range(2):
            if b[j,t] > EPS:
                references.append((j, t, arc(1+t, 3+j, b[j,t])))
        for t in range(6):
            if c[j,t] > EPS:
                references.append((j, 2+t, arc(3+j, n+3+t, c[j,t])))

    def send(i, limit):
        if i == sink:
            return limit
        while pos[i] < len(graph[i]):
            edge = graph[i][pos[i]]
            v, r, cap = edge
            if cap > EPS and level[v] == level[i] + 1:
                pushed = send(v, min(limit, cap))
                if pushed > EPS:
                    edge[2] -= pushed
                    graph[v][r][2] += pushed
                    return pushed
            pos[i] += 1
        return 0.

    while True:
        level = [-1] * (sink+1)
        level[0] = 0
        queue = deque([0])
        while queue:
            i = queue.popleft()
            for j, _, cap in graph[i]:
                if level[j] < 0 and cap > EPS:
                    level[j] = level[i]+1
                    queue.append(j)
        if level[sink] == -1:
            break
        pos = [0] * (sink+1)
        while send(0, np.inf) > EPS:
            pass
    x = np.zeros((n,8))
    for j, t, rev in references:
        x[j,t] = rev[2]
    return x


def tests():
    # The greedy allocation of 1 -> 1 must be undone to allow 2 -> 1.
    b = np.eye(2)
    c = np.zeros((2,6))
    c[0,:2], c[1,0] = 1., 1.
    t = flow(b, c, np.ones(2), np.array([1.,1.,0.,0.,0.,0.]))
    np.testing.assert_allclose(t[:,2:4], b[::-1])
    # Pooled hourly bounds permit this request, but no such session path exists.
    t = flow(b, c, np.array([0.,1.]), np.array([0.,1.,0.,0.,0.,0.]))
    assert t.sum() == 0.


def audit(pages, self_test=False, tol=TOL, prefix='ev'):
    tests()
    raw, _ = load(pages)
    days = pd.read_csv('input/ev_days.csv')
    with np.load('input/ev_aggregate.npz') as agg:
        reference, envelope = agg['reference'], agg['capacity']
    assert len(days) == len(reference) == len(envelope)
    # This enumeration is for comparison with the min-cut value only.
    # The constructive disaggregation above has no access to any of these masks.
    masks = ((np.arange(256)[:,None] >> np.arange(7,-1,-1)) & 1)
    sc = masks[(masks[:,:2].sum(1)>0)&(masks[:,2:].sum(1)>0)]
    assert sc.shape == (189,8)
    if not self_test:
        with np.load('results/'+prefix+'_controls.npz', allow_pickle=False) as z:
            ix = z['idx'].astype(int)
            f, h = z['f'].astype(float)*1000, z['h'].astype(float)*1000
            nets, years, arms = z['n'], z['y'], z['arm'].astype(str)
        m = len(ix)
        assert m and f.shape==(m,2,4) and h.shape==(m,6,4)
        assert all(x.shape==(m,) for x in [ix,nets,years,arms])
        assert set(arms).issubset({'33','36','63','66'})
        assert np.isfinite(f).all() and np.isfinite(h).all()
        assert ix.min()>=0 and ix.max()<len(days)
    rng = np.random.default_rng(2093)
    rows = []
    checked = test_flows = 0
    for i, (key, groups, power, spare, start, end) in enumerate(calendar(raw)):
        site, date, ref = key
        assert tuple(days.loc[i, ['site','date','ref']]) == key
        checked += 1
        t0 = (pd.Timestamp(date)+pd.Timedelta(hours=16)).tz_localize(TZ)
        d = raw[(raw.site==site)&(raw.z>t0)&(raw.a<t0+pd.Timedelta(hours=8))]
        energy = d.e.to_numpy()
        # Direct interval intersections give a second calculation of the clock-hour bounds.
        clock = np.arange(8)
        overlap = np.maximum(0, np.minimum(end[:,None],clock+1)-np.maximum(start[:,None],clock))
        limit = 10.*overlap
        rate = energy/(end-start) if ref=='flat' else np.full(len(energy),10.)
        stop = end if ref=='flat' else start+energy/10.
        direct = rate[:,None]*np.maximum(0,np.minimum(stop[:,None],clock+1)-np.maximum(start[:,None],clock))
        np.testing.assert_allclose(direct, power, atol=1e-9,rtol=0)
        np.testing.assert_allclose(limit[:,2:]-direct[:,2:], spare, atol=1e-9,rtol=0)
        outside = energy-direct.sum(1)
        assert (outside>=-1e-9).all()
        assert (outside<=10*(end-start-overlap.sum(1))+1e-9).all()
        jobs = [] if self_test else np.flatnonzero(ix==i)
        building = []
        for g in range(4):
            w = groups==g
            b = power[w,:2]
            c = spare[w]
            np.testing.assert_allclose(power[w].sum(0),1000*reference[i,:,g], atol=1e-9,rtol=0)
            rhs = np.minimum(b@sc[:,:2].T, c@sc[:,2:].T).sum(0)
            np.testing.assert_allclose(rhs,1000*envelope[i,:,g],atol=1e-9,rtol=0)
            building.append((w,b,c))
            if self_test:
                for cutoff in (3,6):
                    u = rng.random(2)*b.sum(0)
                    v = rng.random(6)*c.sum(0)
                    v[cutoff:] = 0
                    if v.sum()>EPS:
                        v *= u.sum()/v.sum()
                    else:
                        u[:] = 0
                    x = flow(b,c,u,v)
                    gap = np.max(sc[:,2:]@v-(1-sc[:,:2])@u-rhs,initial=0.)
                    np.testing.assert_allclose(u.sum()-x[:,:2].sum(),gap,atol=1e-9,rtol=0)
                    np.testing.assert_allclose(x[:,:2].sum(1),x[:,2:].sum(1),atol=1e-9,rtol=0)
                    test_flows += 1
        for j in jobs:
            deadline = int(arms[j][-1])
            y = power.copy()
            deficit = match = gap = transferred = 0.
            for g,(w,b,c) in enumerate(building):
                u, v = f[j,:,g], h[j,:,g]
                allowed = c.copy()
                allowed[:,deadline:] = 0.
                x = flow(b,allowed,np.maximum(u,0),np.maximum(v,0))
                y[w,:2] -= x[:,:2]
                y[w,2:] += x[:,2:]
                match = max(match,np.max(abs(x.sum(0)-np.r_[u,v])))
                moved = x[:,:2].sum()
                transferred += moved
                deficit = max(deficit,u.sum()-moved,v.sum()-moved)
                gap = max(gap,np.max(sc[:,2:]@v-(1-sc[:,:2])@u-1000*envelope[i,:,g]))
            session_err = np.max(abs(outside+y.sum(1)-energy),initial=0.)
            window_err = max(np.max(y-limit,initial=0.),np.max(-y,initial=0.))
            late = abs(h[j,deadline:,:]).sum()
            ok = max(match,deficit,gap,late)<=tol and max(session_err,window_err)<=1.e-9
            rows.append(dict(control_row=j,idx=i,n=nets[j],y=years[j],arm=arms[j],
                             sessions_in_window=len(y),shifted_kWh=transferred,
                             max_building_deficit_kWh=deficit,max_hour_error_kWh=match,
                             max_session_energy_error_kWh=session_err,max_window_error_kWh=window_err,
                             max_cut_violation_kWh=gap,late_requested_kWh=late,passed=int(ok)))
    assert checked == len(days)
    if self_test:
        print('Passed synthetic cases and',test_flows,'random max-flow / cut comparisons on',checked,'source days and baselines.')
        return
    assert len(rows)==m
    data = pd.DataFrame(rows).sort_values('control_row')
    data.to_csv(Path('results')/(prefix+'_audit.csv'), index=False)
    print('Disaggregated schedules:',m,'passed:',data.passed.sum(),'building tolerance (kWh):',tol)
    print(data.filter(regex='^max_|^late_').max())
    if not data.passed.all():
        raise ValueError('Disaggregation discrepancies above tolerance. Inspect ev_audit.csv.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pages',nargs=3)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--tol-kwh',type=float,default=TOL)
    parser.add_argument('--prefix',choices=['ev','local13','joint13'],default='ev')
    args=parser.parse_args()
    audit(args.pages,args.self_test,args.tol_kwh,args.prefix)
