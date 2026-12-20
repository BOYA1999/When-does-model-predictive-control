"""Conservative local scheduling. Each candidate is accepted only after eight phase-domain AC checks."""
import os
from ev import *
from ieee13 import flow
class Local:
    def __init__(self,arm):
        self.D=d=cp.Parameter((8,4))
        self.base=base=cp.Parameter(8)
        self.budget=budget=cp.Parameter(6)
        self.rhs=cap=cp.Parameter((len(S),4))
        self.b=b=cp.Variable((2,4));self.f=f=cp.Variable((2,4))
        self.c=c=cp.Variable((6,4));self.h=h=cp.Variable((6,4))
        self.p=p=cp.Variable((8,4));F=cp.Variable()
        dc=d+cp.vstack([-b-f,c+h])
        C=[b>=0,b<=.2,c>=0,c<=.2,f>=0,f<=.06,h>=0,h<=.14,
           cp.sum(b,axis=0)==.9*cp.sum(c,axis=0),cp.sum(f,axis=0)==cp.sum(h,axis=0),
           U@h-(1-S)@f<=cap,p>=.97*dc,p>=dc/.97,p<=.38,.97*dc>=-.38,
           cp.sum(p[:2],axis=1)+F<=base[:2],cp.sum(p[2:],axis=1)<=base[2:]+budget]
        if arm[0]=='3':C.append(c[3:]==0)
        if arm[1]=='3':C.append(h[3:]==0)
        self.prob=cp.Problem(cp.Maximize(F-1e-5*cp.sum(p)),C)
    def solve(self,d,base,cap,budget):
        self.D.value=d;self.base.value=base.sum(1);self.rhs.value=cap;self.budget.value=budget
        self.prob.solve(solver=cp.CLARABEL,tol_gap_rel=1.e-10,tol_feas=1.e-10,tol_gap_abs=1.e-10,max_iter=180)
        if self.b.value is None:raise ValueError(self.prob.status)
        b,c,f,h=[np.clip(x.value,0,max_) for x,max_ in zip([self.b,self.c,self.f,self.h],[.2,.2,.06,.14])]
        for x,y,e in [(b,c,.9),(f,h,1.)]:
            common=np.minimum(x.sum(0),e*y.sum(0))
            x*=common/np.maximum(1e-14,x.sum(0));y*=common/np.maximum(1e-14,y.sum(0))/e
        p=pw(d+np.vstack([-b-f,c+h]))
        return b,c,f,h,p
def assess(a,p):
    z=flow(a.ravel(),p.reshape(-1,4),np.zeros_like(p.reshape(-1,4)))
    return np.stack([z['head'],z['vmin'],z['vmax'],z['vuf'],z['head_amps'].max(1),np.max(abs(p.reshape(-1,4))/.4/np.minimum(1,z['vm'].min(2)),axis=1),abs(z['p_balance'])],axis=-1).reshape(len(a),8,-1)
def task3(job):
    y,arm=job
    t=pd.read_csv('input/ev_days.csv')
    with np.load('input/ev_aggregate.npz') as z:e,C=z['reference'],z['capacity']
    a,D=map(np.stack,zip(*[background(y,r.date)[1:] for _,r in t.iterrows()]))
    D+=e
    base=pw(D)
    Z=assess(a,base)
    peak=Z[:,:,0].max(1);budget=peak[:,None]-Z[:,2:,0]
    m=Local(arm)
    idx=np.arange(len(a))
    b,c,f,h,p=[np.zeros((len(a),T,4)) for T in [2,6,2,6,8]]
    it=np.zeros(len(a),int)
    for k in range(12):
        for i in idx:
            b[i],c[i],f[i],h[i],p[i]=m.solve(D[i],base[i],C[i],budget[i])
            it[i]+=1
        R=assess(a,p)
        excess=R[:,2:,0]-peak[:,None]
        idx=np.where(excess.max(axis=1)>1.e-7)[0]
        if not len(idx):break
        budget=np.maximum(0,budget-np.where(excess>1.e-7,1.15*excess+1e-6,0))
    rows=[];ctrl=[]
    for i,r in t.iterrows():
        def ok(z):return z[:,1].min()>=.95-1e-7 and (z[:,2:6].max(axis=0)<=[1.0500001,2.,600.,1.0000001]).all()
        X=R[i];rise=X[:,0].max()-peak[i]
        rows.append(dict(y=y,idx=i,arm=arm,site=r.site,date=r.date,ref=r.ref,iterations=it[i],
            F=(base[i,:2]-p[i,:2]).sum(1).min(),baseOK=int(ok(Z[i])),physical=int(ok(X)),peak=peak[i],rise=rise,
            vmin=X[:,1].min(),vmax=X[:,2].max(),vuf=X[:,3].max(),headA=X[:,4].max(),util=X[:,5].max(),err=X[:,6].max(),
            cut_err=(U@h[i]-(1-S)@f[i]-C[i]).max(),balanced=max(abs(b[i].sum(0)-.9*c[i].sum(0)).max(),abs(f[i].sum(0)-h[i].sum(0)).max())))
        ctrl.append(dict(n=13,y=y,arm=arm,idx=i,a=a[i],base=base[i],p=p[i],q=p[i]*0,f=f[i],h=h[i],b=b[i],c=c[i],original=Z[i],replayed=X))
    return rows,ctrl
if __name__=='__main__':
    R=[];C=[]
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS', '2'))) as ex:
        for rows,cont in ex.map(task3,[(y,arm) for y in [20,22] for arm in ['33','36','63','66']]):
            R.extend(rows);C.extend(cont)
    df=pd.DataFrame(R)
    df.to_csv(OUT/'local13.csv',index=False)
    np.savez_compressed(OUT/'local13_controls.npz',**{k:np.stack([r[k] for r in C]) for k in C[0]})
    print(df.select_dtypes('number').agg(['min','max']).T)
    df['qual']=(df.F>=.5)&(df.rise<=.001)&(df.physical==1)&(df.baseOK==1)
    print(df.groupby(['ref','arm']).agg({'F':'mean','qual':'sum','rise':'max','physical':'sum','iterations':'mean'}))
