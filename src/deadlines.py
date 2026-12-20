"""Factorial deadline experiment. Exogenous 60-kW reference load remains in every hour.
Only the deferred EV obligation or incremental battery recharge has an earlier cutoff."""
import os
from experiment import *
def solve(job):
    n,y,arm=job
    g=Grid(n);a,d=get(y);m=Model(g,H=6,peak=0)
    r=pd.read_csv(OUT/'daily.csv',usecols=['n','y','arm','eligible','day','peak0','F'])
    ref=r.query('arm=="neutral" and eligible==1 and n==@n and y==@y')
    # Changing only windows, leave Q commands available during the entire six-hour horizon.
    constraints=list(m.problem.constraints)
    if arm in ['B3E6','B3E3']:constraints+=[m.c[3:]==0]
    if arm in ['B6E3','B3E3']:constraints+=[m.h[3:]==0]
    m.problem=cp.Problem(m.problem.objective,constraints)
    rows=[]
    for s in ref.itertuples():
        day=s.day;i=day-1
        row=m.solve(a[i],d[i],s.peak0)
        base,p,q,v,j,ss,ll=m.replay
        row.update(n=n,y=y,day=day,arm=arm,peak_delta=(ss.real.sum(axis=1)+ll).max()-s.peak0,b_late=m.c.value[3:].sum(),e_late=m.h.value[3:].sum())
        rows.append(row)
    return pd.DataFrame(rows)
if __name__=='__main__':
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS', '2'))) as pool:
        D=pd.concat(pool.map(solve,[(n,y,k) for k in ['B3E6','B6E3','B3E3'] for n in [33,69] for y in [22,20]]))
    assert D.peak_delta.max()<2e-6 and D.balance.max()<1e-8
    assert D[['a_line','a_conv','r_line','r_conv']].max().max()<1.000001
    assert D[['a_vmax','r_vmax']].max().max()<1.050001 and D[['a_vmin','r_vmin']].min().min()>.949999
    print(len(D),D.inaccurate.sum(),(D.backoff<1).sum(),D.peak_delta.max(),D.balance.max())
    print(D.loc[D.arm.str.startswith('B3'),'b_late'].max(),D.loc[D.arm.str.endswith('E3'),'e_late'].max())
    D.to_csv(OUT/'deadlines.csv',index=False)
    W=D.pivot(index=['n','y','day'],columns='arm',values='F')
    r=pd.read_csv(OUT/'daily.csv')
    for k,name in [('neutral','three'),('n6','B6E6')]:
        W[name]=r[r.arm==k].set_index(['n','y','day']).F
    W['intxn']=W.B6E6-W.B6E3-W.B3E6+W.B3E3
    W['share']=(W.B6E3-W.B3E3)/(W.B6E6-W.B3E3)
    print('max difference from original 3 h',abs(W.B3E3-W.three).max())
    print(W.groupby(level=[0,1]).mean().round(6))
    print(W.groupby(level=[0,1]).apply(lambda x:(x>=.5).sum()))
    print((W>=.5).sum())
    W.to_csv(OUT/'factorial.csv')
