import os
from experiment import *
from sessions import cuts
S,U=cuts()
def background(y,date):
    i=(pd.Timestamp(date)-pd.Timestamp('2018-09-01')).days+{20:243,22:31}[y]
    a,L,G=data(y)
    return i,a[i,16:],L[i,16:]-0.30*G[i,16:,None]
def baseflow(g,a,d):
    p0=pw(d)
    v,j,s,l=g.ac(a,p0,0*p0)
    ok=v.min()>=.95 and v.max()<=1.05 and (j/g.limit).max()<=1 and (abs(p0)/np.minimum(1.,v[:,g.sites])).max()<=.4
    return bool(ok),(s.real.sum(axis=1)+l)
class PerCar(Model):
    def __init__(self,g,arm):
        super().__init__(g,H=6,peak=0)
        constraints=self.problem.constraints.copy()
        if arm[-2]=='3':constraints+=[self.c[3:]==0]
        if arm[-1]=='3':constraints+=[self.h[3:]==0]
        if arm.startswith('pool'):
            self.evR=cp.Parameter((8,4))
            constraints+=[self.f<=self.evR[:2],self.h<=.2-self.evR[2:]]
        else:
            self.rhs=cp.Parameter((len(S),4))
            constraints+=[U@self.h-(1-S)@self.f<=self.rhs]
        self.problem=cp.Problem(self.problem.objective,constraints)
def task(job):
    n,y,arm=job;g=Grid(n);m=PerCar(g,arm)
    ev=np.load('input/ev_aggregate.npz')
    e,C=ev['reference'],ev['capacity']
    t=pd.read_csv('input/ev_days.csv')
    rows=[];ctrl=[]
    for k,r in t.iterrows():
        day,a,d=background(y,r.date)
        d+=e[k]
        ok,head=baseflow(g,a,d)
        row=dict(n=n,y=y,idx=k,day=day+1,site=r.site,date=r.date,ref=r.ref,arm=arm,eligible=int(ok),peak0=head.max())
        rows.append(row)
        if not ok:continue
        if arm.startswith('pool'):m.evR.value=e[k]
        else:m.rhs.value=C[k]
        z=m.solve(a,d,head.max())
        base,p,q,v,j,s,l=m.replay
        row.update(z);row.update(peak_delta=(s.real.sum(axis=1)+l).max()-head.max(),cut_err=(U@m.h.value-(1-S)@m.f.value-C[k]).max(),late_b=m.c.value[3:].sum(),late_h=m.h.value[3:].sum())
        if not arm.startswith('pool'):
            ctrl.append(dict(n=n,y=y,idx=k,arm=arm,f=m.f.value.copy(),h=m.h.value.copy(),p=p.copy(),q=q.copy(),base=base.copy(),a=a.copy()))
    return rows,ctrl
if __name__=='__main__':
    jobs=[(n,y,arm) for arm in ['33','36','63','66','pool33','pool36'] for n in [33,69] for y in [20,22]]
    R=[];C=[]
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS', '2'))) as pool:
        jobs={pool.submit(task,j):j for j in jobs}
        for fut in cf.as_completed(jobs):
            rows,c=fut.result();R+=rows;C+=c;print(jobs[fut],len(c),flush=True)
    d=pd.DataFrame(R).sort_values(['n','y','idx','arm'])
    d.to_csv(OUT/'ev_outcomes.csv',index=False)
    C.sort(key=lambda d:(d['n'],d['y'],d['idx'],d['arm']))
    np.savez_compressed(OUT/'ev_controls.npz',**{k:np.stack([r[k] for r in C]) for k in C[0]})
    z=d[~d.arm.str.startswith('pool')]
    print(z[['cut_err','peak_delta','balance','r_line','r_conv','a_vmax','r_vmax']].max(), z[['a_vmin','r_vmin']].min())
    print(d.groupby(['site','ref','arm']).agg({'eligible':'sum','F':'mean','f':'mean','inaccurate':'sum','peak_delta':'max'}))
