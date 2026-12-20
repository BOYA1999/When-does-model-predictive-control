"""R4 | Paired fixed requests. Rebuild both the historical forecast and the full-information benchmark.
Run from this directory. Outputs use kW for bid only, MW for all other power fields.
"""
import os
for x in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[x]='1'
from forecast import setdata, check
from mpc import np,pd,Grid,OUT,pw,Restore,plan,evaluate,cf,Model
from pathlib import Path
from time import perf_counter
K=['n','y','day']
BIDS=np.arange(50,1001,50)
policies=['frozen','static','lag','perfect']
def cohort():
    t=pd.read_csv(OUT/'forecast.csv')
    a=t[t.group=='annual']
    m=a.groupby(K)[['baseOK','planOK']].min().min(axis=1)
    m=m[m==1]
    s=a[(a.arm==66)&a.method.isin(['joint','oracle'])].pivot(index=K,columns='method',values='safe').loc[m.index].reset_index()
    assert len(s)==1234 and s.notna().all().all()
    return s
def planning(job):
    n,y,mode=job
    g,ix,a,L,pv,ev,d,aa,LL,pvf,ef=setdata(n,y,False)
    dh=LL+ef-pvf[:,:,None]
    if mode=='oracle':aa=a;dh=d
    v,head=check(g,a,pw(d),d*0)
    good,hat=check(g,aa[28:],pw(dh[28:]),dh[28:]*0)
    model=Model(g,H=6,ev=.06,peak=0)
    R=[]
    for i in range(56,365):
        if not good[i-28]:continue
        z=model.solve(aa[i],dh[i],hat[i-28].max())
        if not v[i]:continue
        b,f,c,h,q=[x.value.copy() for x in (model.b,model.f,model.c,model.h,model.q)]
        safe=.97*(b+f).sum(1).min()
        R.append(dict(n=n,y=y,day=i+1,mode=mode,safe=safe,b=b,f=f,c=c,h=h,q=q,base=pw(d[i]),head=head[i],a=a[i],d=d[i],a_hat=aa[i],d_hat=dh[i],flag=z['inaccurate']))
    print('planned',job,len(R),flush=True)
    return R
def items(L):
    return {k:np.stack([r[k] for r in L]) for k in L[0]}
def read():
    with np.load(OUT/'bid_plans.npz',allow_pickle=False) as f:return dict(f)
def scale(r,bid):
    u=bid/1000/r['safe']
    assert 0<u<=1
    return dict(r,**{k:r[k]*u for k in ['b','c','f','h','q']},request=bid/1000)
def schedule(job):
    ids=job
    D=read()
    n=int(D['n'][ids[0]])
    g=Grid(n)
    cache={k:Restore(g,k) for k in range(2,7)}
    R=[];C=[];start=perf_counter()
    for i in ids:
        raw={k:x[i] for k,x in D.items()}
        assert raw['n']==n
        for bid in BIDS[BIDS/1000<=raw['safe']]:
            r=scale(raw,bid)
            for p in (['oracle'] if r['mode']=='oracle' else policies):
                c,stat=plan(r,'frozen' if p=='oracle' else p,cache)
                e,head=evaluate(g,r,c)
                R.append(dict(i=i,**{k:r[k] for k in K},bid=bid,policy=p,**e,flags=(stat==1).sum(),fallback=(stat==2).sum()))
                C.append(dict(i=i,bid=bid,policy=p,c=c,head=head,status=stat))
    print('done',n,ids[0],len(R),round(perf_counter()-start,1),flush=True)
    return R,C
def main():
    t=perf_counter()
    workers=int(os.getenv('MPC_WORKERS','10'))
    # Preserve the order of solves within each original model cache.
    batches=10
    with cf.ProcessPoolExecutor(max_workers=workers) as pool:
        R=[]
        for v in pool.map(planning,[(n,y,p) for n in [33,69] for y in [20,22] for p in ('joint','oracle')]):R+=v
        D=items(R)
        frame=pd.DataFrame({k:D[k] for k in K+['mode','safe']})
        v=frame.pivot(index=K,columns='mode',values='safe').sort_index()
        u=cohort().set_index(K)
        assert v.index.equals(u.index)
        print('Max DC floor discrepancy MW',abs(v-u).max(),flush=True)
        assert abs(v-u).max().max()<1e-6
        for p in v.columns:assert (np.floor(v[p]*20)==np.floor(u[p]*20)).all()
        np.savez_compressed(OUT/'bid_plans.npz',**D)
        jobs=[]
        for p in ['joint','oracle']:
            for n in (69,33):
                ix=np.flatnonzero((D['n']==n)&(D['mode']==p))
                jobs.extend([ix[k::batches] for k in range(min(batches,len(ix)))])
        R=[];C=[]
        for r,c in pool.map(schedule,jobs):R+=r;C+=c
    pd.DataFrame(R).to_csv(OUT/'bid_outcomes.csv',index=False)
    np.savez_compressed(OUT/'bid_controls.npz',**items(C))
    print('trajectories',len(R),'seconds',perf_counter()-t)
if __name__=='__main__':main()
