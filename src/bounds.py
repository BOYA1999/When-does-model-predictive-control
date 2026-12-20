"""Numerical upper comparison. No tie breaker or guard bands. Contrast against AC replay."""
import os
from experiment import *
def subset(idx):
    n,y,arm=idx
    g=Grid(n)
    cfg=scenarios[arm]
    a,d=get(y)
    ref=pd.read_csv(OUT/('day_%s_%s_%s.csv'%idx)) if (OUT/('day_%s_%s_%s.csv'%idx)).exists() else pd.read_csv(OUT/'daily.csv').query('arm==@arm and n==@n and y==@y')
    m=Model(g,**cfg,raw=True)
    R=[]
    for j in ref[ref.eligible==1].itertuples():
        i=j.day-1;sl=slice(j.start-16,j.start-16+m.A+m.H)
        m.a.value=a[i,sl,None];m.d.value=d[i,sl]
        m.pbase.value=pw(m.d.value[:m.A]).sum(axis=1)
        if m.peak is not None:m.cap.value=j.peak0+m.peak
        m.problem.solve(solver=cp.CLARABEL,max_iter=200)
        inf=m.problem._solver_cache['CLARABEL'].get_info()
        up=-inf.cost_dual
        R.append([n,y,arm,j.day,j.F,up,1000*(up-j.F),m.problem.status,inf.res_dual])
    return R
if __name__=='__main__':
    work=[(n,y,arm) for arm in ['neutral','n6','aligned','restore','n4','alignedFree'] for n in [33,69] for y in [22,20]]
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS', '2'))) as pool:
        rows=[x for a in pool.map(subset,work) for x in a]
    df=pd.DataFrame(rows,columns='n y arm day replay relaxed_dual difference_kW status dual_residual'.split())
    df.to_csv(OUT/'relaxation.csv',index=False)
    print(df.groupby('arm').agg({'difference_kW':['min','median','max'],'dual_residual':'max','relaxed_dual':'max'}))
