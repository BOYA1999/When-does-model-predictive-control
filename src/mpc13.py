"""Closed-loop battery-only retiming for R2's joint unbalanced JPL experiments.
Run after joint13.py. Assumed hourly intervals, MW, MVAr and MWh.
All changes to EV and battery activations and EV repayments are forbidden.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import numpy as np, pandas as pd, cvxpy as cp
from joint13 import prepare13
from phase_local import assess
from ieee13 import flow
from grid import pw
from sessions import cuts
OUT=Path('results')
POLICIES=['frozen','static','lagged','current','perfect','lag04','lag095']
def sample():
    cols=['idx','y','info','arm','method']
    with np.load(OUT/'joint13_controls.npz') as z:
        dt={k:z[k] for k in z.files}
    cases=pd.DataFrame({k:dt[k] for k in cols})
    use=cases[(cases.arm.str.startswith('6'))&(cases.method!='oracle')].copy()
    assert len(use)==408
    use['safe']=.97*(dt['b'][use.index]+dt['f'][use.index]).sum(2).min(1)
    frames=[]
    for target in [.3,.5]:
        r=use.copy()
        r['request']=target
        r['accepted']=(r.safe>=target).astype(int)
        r['alpha']=r.accepted*target/np.maximum(r.safe,1e-12)
        frames.append(r)
    allrows=pd.concat(frames,axis=0).rename_axis('r2row').reset_index()
    allrows['case']=np.arange(len(allrows))
    R=allrows[allrows.accepted==1].copy().reset_index(drop=True)
    W={}
    for k in ['b','c','f','h']:W[k]=dt[k][R.r2row]*R.alpha.values[:,None,None]
    N=len(R)
    for k in ['a','af']:W[k]=np.full((N,8),np.nan)
    for k in ['d','dh']:W[k]=np.full((N,8,4),np.nan)
    for (y,mode),g in R.groupby(['y','info']):
        ids,cap,a,d,af,dh,*_=prepare13(y,mode)
        ix=np.array([list(ids).index(k) for k in g.idx])
        assert min(ix)>=56 and max(ix)<=89
        for key,arr in zip(('a','d','af','dh'),(a,d,af,dh)):W[key][g.index]=arr[ix]
    assert all(np.isfinite(x).all() for x in W.values())
    assert np.allclose(pw(W['d']),dt['base'][R.r2row],rtol=0,atol=1e-12)
    return allrows,R,W

def prediction(a,d,af,dh,t,policy):
    """Only the realized prefix through t-1 is visible for strict policies."""
    if policy=='static':return af[:,t:],dh[:,t:]
    if policy=='perfect':return a[:,t:],d[:,t:]
    lag=int(policy!='current')
    rho={'lag04':.4,'lag095':.95}.get(policy,.7)
    last=t-lag
    correction=rho**np.arange(lag,8-last)
    ah=af[:,t:]+(a[:,last]-af[:,last])[:,None]*correction[None,:]
    dd=dh[:,t:]+(d[:,last]-dh[:,last])[:,None,:]*correction[None,:,None]
    return np.maximum(0.,ah),dd

class LP:
    def __init__(self,T):
        self.T=T
        self.g=cp.Parameter((T,4))
        self.h=cp.Parameter(T)
        self.cap=cp.Parameter((T,4))
        self.energy=cp.Parameter(4)
        self.c=c=cp.Variable((T,4))
        self.P=P=cp.Variable()
        approx=self.h+cp.sum(cp.multiply(self.g,c),axis=1)
        self.problem=cp.Problem(cp.Minimize(P+1e-4*cp.sum_squares(c)),
            [c>=0,c<=self.cap,cp.sum(c,axis=0)==self.energy,approx<=P])
    def solve(self,E,vmax,H,G):
        self.g.value=G
        self.h.value=H
        self.cap.value=vmax
        self.energy.value=E
        self.problem.solve(solver=cp.CLARABEL,tol_gap_abs=1e-9,tol_gap_rel=1e-9,tol_feas=1e-9,max_iter=160)
        if self.problem.status not in ('optimal','optimal_inaccurate'):raise RuntimeError(self.problem.status)
        C=np.maximum(0,np.minimum(vmax,self.c.value))
        return C,self.P.value,int(self.problem.status!='optimal')

def linearize(a,d,c):
    """Jacobian of the predicted nonlinear AC head power at the scheduled operating point."""
    x=d+c
    eps=1.e-4
    plus=np.concatenate([x[...,None,:],x[...,None,:]+np.eye(4)[None,None,:,:]*eps],axis=2)
    p=pw(plus.reshape(-1,4))
    z=flow(np.repeat(a.ravel(),5),p,0*p)
    val=z['head'].reshape(*x.shape[:2],5)
    G=(val[:,:,1:]-val[:,:,:1])/eps
    assert G.min()>.75 and G.max()<1.5
    return val[:,:,0]-(G*c).sum(-1),G

def step(a,d,E,solver):
    n,T=a.shape
    assert np.min(E)>=-1.e-7 and np.max(E-.2*T)<1e-7
    E=np.clip(E,0,.2*T)
    # Prefer 380 kW converter reserve. If a future site becomes infeasible
    # because of previous commitments, restore its 200 kW charging bounds.
    ub=np.clip(.38*.97-d,0,.2)
    relaxed=ub.sum(1)<E
    ub=np.where(relaxed[:,None,:],.2,ub)
    plan=np.tile(E[:,None,:]/T,(1,T,1))
    inaccurate=np.zeros(n,int)
    objective=np.zeros(n)
    if T>1:
        for k in range(2):
            H,G=linearize(a,d,plan)
            for i in range(n):
                plan[i],objective[i],flag=solver.solve(E[i],ub[i],H[i],G[i])
                inaccurate[i]+=flag
    else:
        p=pw((d+plan).reshape(-1,4))
        objective=flow(a.ravel(),p,p*0)['head']
    return plan,relaxed.sum(1),inaccurate,objective

def control(W,policy,models):
    A,D,AF,DH=[W[k] for k in ['a','d','af','dh']]
    C=W['c'].copy()
    objective=np.full((len(A),6),np.nan)
    relax=np.zeros(len(A),int)
    inacc=relax.copy()
    if policy=='frozen':return C,relax,inacc,objective
    E=W['b'].sum(1)/.90
    H=W['h']
    for t in range(2,8):
        lagged=policy in ['lagged','lag04','lag095']
        stop=t if lagged else (t+1 if policy=='current' else (0 if policy=='static' else 8))
        a,d=prediction(A[:,:stop],D[:,:stop],AF,DH,t,policy)
        # A deliberately different suffix must not affect policy inputs.
        if lagged:
            ar,dr=prediction(A,D,AF,DH,t,policy)
            assert np.array_equal(a,ar) and np.array_equal(d,dr)
        U,dropped,flag,P=step(a,d+H[:,t-2:],E,models[8-t])
        objective[:,t-2]=P
        relax+=dropped
        inacc+=flag
        if policy in ('static','perfect'):
            C=U
            break
        C[:,t-2]=U[:,0]
        E=E-U[:,0]
    return C,relax,inacc,objective

def replay(W,C,R):
    a,d,b,f,h=[W[k] for k in ['a','d','b','f','h']]
    base=pw(d)
    Z=assess(a,base)
    X=pw(d+np.concatenate([-b-f,C+h],axis=1))
    V=assess(a,X)
    peak=Z[:,:,0].max(1)
    delta=V[:,:,0].max(1)-peak
    delivery=(base[:,:2]-X[:,:2]).sum(2).min(1)
    ok=(V[:,:,1].min(1)>=.95-1e-7)&(V[:,:,2:6].max(1)<=[1.0500001,2.,600.,1.0000001]).all(1)
    eq=np.max(abs(C.sum(1)-b.sum(1)/.9),axis=1)
    balance=np.max(abs(f.sum(1)-h.sum(1)),axis=1)
    S,U=cuts()
    with np.load('input/ev_aggregate.npz') as x:cap=x['capacity'][R.idx.values]
    cut=(U@h-(1-S)@f-cap).max((1,2))
    assert np.max(cut)<1.e-7 and np.max(eq)<1.e-7 and np.max(balance)<1.e-7
    assert np.max(abs(h[R.arm.astype(str)=='63',3:]))<1e-7
    assert np.min(C)>=-1e-7 and np.max(C)<=.2000001
    assert np.min(delivery-R.request.values)>=-1e-7
    assert np.max(V[:,:,6])<1.e-7
    r=R.copy()
    r['delivery']=delivery
    r['rise']=delta
    r['physical']=ok.astype(int)
    for limit in [1,10,50]:
        r['over'+str(limit)]=(delta>limit/1000).astype(int)
    r['success']=((delta<=.001)&ok&(delivery>=R.request.values-1.e-7)).astype(int)
    r['peak']=peak
    r['peak_hour']=16+V[:,:,0].argmax(1)
    r['vmin']=V[:,:,1].min(1);r['vmax']=V[:,:,2].max(1)
    r['vuf']=V[:,:,3].max(1);r['headA']=V[:,:,4].max(1)
    r['util']=V[:,:,5].max(1)
    r['debt_err']=eq;r['balance']=balance;r['cut_err']=cut
    r['dc_changed']=abs(C-W['c']).sum((1,2))*.5
    r['dc_max']=C.max((1,2))
    r['hourly_error']=V[:,:,6].max(1)
    return r,V

def summarize(combined):
    base=['info','arm','method','request']
    r=combined[combined.accepted.eq(1)].copy()
    b=r[r.policy.eq('frozen')].set_index('case')
    r['gain']=np.maximum(0,r.success-r.case.map(b.success))
    r['loss']=np.maximum(0,r.case.map(b.success)-r.success)
    r['fail_physical']=1-r.physical
    r['rise_kW']=r.rise*1000
    g=r.groupby(base+['policy']).agg(n=('case','size'),successful=('success','sum'),
        salvaged=('gain','sum'),lost=('loss','sum'),failed1=('over1','sum'),
        failed10=('over10','sum'),failed50=('over50','sum'),electrical=('fail_physical','sum'),
        median_kW=('rise_kW','median'),mean_kW=('rise_kW','mean'),
        p95_kW=('rise_kW',lambda v:v.quantile(.95)),dc_changed_kWh=('dc_changed',lambda v:v.mean()*1000))
    g=g.astype({c:'int' for c in ['successful','salvaged','lost','failed1','failed10','failed50','electrical']})
    g.to_csv(OUT/'mpc13_summary.csv')
    print(g.query('arm=="63" and method=="joint"').round(3).to_string())
    checks=r.groupby('policy').agg(warning=('solver_flag','sum'),cap_relax=('relax','sum'),
        minV=('vmin','min'),maxV=('vmax','max'),VUF=('vuf','max'),A=('headA','max'),
        utilization=('util','max'),max_debt=('debt_err','max'),max_ev=('balance','max'),
        max_cut=('cut_err','max'),max_pf=('hourly_error','max'))
    checks.to_csv(OUT/'mpc13_checks.csv')
    print(checks.to_string())

def main():
    rows,R,W=sample()
    models={k:LP(k) for k in range(1,7)}
    data=[];C=[];X=[];P=[]
    for policy in POLICIES:
        c,relax,flags,obj=control(W,policy,models)
        r,V=replay(W,c,R)
        r['policy']=policy;r['relax']=relax;r['solver_flag']=flags
        r=pd.concat([r,rows[rows.accepted.eq(0)].assign(policy=policy,success=0)],ignore_index=True)
        data.append(r.sort_values('case'))
        C.append(c);X.append(V);P.append(obj)
        print(policy,len(r),int(r.success.sum()),int(relax.sum()),int(flags.sum()),flush=True)
    combined=pd.concat(data,ignore_index=True)
    assert combined.groupby('case').size().eq(len(POLICIES)).all()
    assert combined.groupby('case').delivery.nunique().max()==1
    assert np.max(np.ptp(np.stack(X)[:,:,:2,:],axis=0))<1.e-10
    combined.to_csv(OUT/'mpc13.csv',index=False)
    np.savez_compressed(OUT/'mpc13_controls.npz',case=R.case.values,r2row=R.r2row.values,
        policy=np.array(POLICIES),cnew=np.stack(C),replayed=np.stack(X),obj=np.stack(P),**W)
    summarize(combined)

    diagnostic(combined,R,W)
    verify()

def diagnostic(combined,R,W):
    """Disentangle the immutable EV return from remaining battery charging.
    Debt left unpaid makes the zero-charge replay diagnostic only.
    """
    X=pw(W['d']+np.concatenate([-W['b']-W['f'],W['h']],axis=1))
    base=assess(W['a'],pw(W['d']))[:,:,0]
    ref=assess(W['a'],X)[:,:,0].max(1)-base.max(1)
    paired=combined[combined.accepted.eq(1)].pivot(index='case',columns='policy',values='rise').sort_index()
    assert np.array_equal(paired.index,R.case)
    assert np.min(paired.min(1).values-ref)>-1e-8
    diag=R.copy()
    diag['zero_charge_rise']=ref
    diag['peak_hour']=16+base.argmax(1)
    for k in POLICIES:diag[k]=paired[k].values
    diag['marginal']=(diag.lagged.gt(.000001)&diag.lagged.le(.001)).astype(int)
    diag['explained']=((diag.marginal==1)&(abs(diag.lagged-ref)<=1.e-6)).astype(int)
    diag.to_csv(OUT/'mpc13_diagnostics.csv',index=False)
    # Each unit is a JPL day, with the two backgrounds paired in every draw.
    M=10000
    rng=np.random.default_rng(1307)
    positions=(rng.integers(0,34,size=(M,5,1))+np.arange(7))%34
    idx=positions.reshape(M,-1)[:,:34]
    keys=['info','arm','method','request']
    records=[]
    D=combined[combined.policy=='frozen']
    for key,m in D.groupby(keys):
        r=diag[(diag['info']==key[0])&(diag.arm==key[1])&(diag.method==key[2])&(diag.request==key[3])]
        assert len(m)==68
        date=np.sort(m.idx.unique())
        assert len(date)==34
        j=np.searchsorted(date,r.idx)
        N=np.bincount(j,minlength=34)
        total=N[idx].sum(1)
        for threshold in (1.e-6,.0005,.001,.010,.050,.1):
            for comp in ['frozen','static','perfect']:
                x=(r.lagged<=threshold).astype(int)
                y=(r[comp]<=threshold).astype(int)
                day=np.bincount(j,weights=x-y,minlength=34)
                count=day[idx].sum(1)
                valid=total>0
                low,high=np.percentile(100*count[valid]/total[valid],[2.5,97.5])
                payload=dict(zip(keys,key))
                payload.update(tol_kW=threshold*1000,comparison=comp,n=len(r),days=len(date),accepted_dates=int((N>0).sum()),
                    lagged=x.sum(),control=y.sum(),salvaged=int((x>y).sum()),lost=int((x<y).sum()),
                    change_pp=100*(x-y).mean(),lo_pp=low,hi_pp=high,valid_draws=valid.sum(),
                    zero_charge_over=(r.zero_charge_rise>threshold).sum())
                records.append(payload)
    pd.DataFrame(records).to_csv(OUT/'mpc13_paired.csv',index=False)

def verify():
    """Reconstruct every accepted trajectory from R2 rows and replay all electrical constraints."""
    C=pd.read_csv(OUT/'mpc13.csv',dtype={'arm':str})
    rows,r,W=sample()
    assert len(C)==len(rows)*len(POLICIES)
    assert C[C.accepted==0].success.eq(0).all()
    with np.load(OUT/'mpc13_controls.npz') as z:
        V=z['replayed'];G=z['cnew']
        assert list(z['policy'])==POLICIES and np.array_equal(z['case'],r.case.values)
        assert all(np.allclose(W[k],z[k],atol=1e-12,rtol=0) for k in W)
    for m,policy in enumerate(POLICIES):
        q,v=replay(W,G[m],r)
        x=C[(C.policy==policy)&(C.accepted==1)].sort_values('case')
        assert np.max(abs(V[m]-v))<1e-7
        for k in ['rise','physical','success','delivery','debt_err','balance','cut_err']:
            assert np.allclose(q[k],x[k],atol=1e-9,rtol=0)
        if policy in ['lagged','lag04','lag095']:
            # Inject extreme values into each still-unobserved suffix.
            for t in range(2,8):
                aa=W['a'].copy();dd=W['d'].copy()
                aa[:,t:]+=2.0;dd[:,t:]-=1.0
                p=prediction(aa,dd,W['af'],W['dh'],t,policy)
                v=prediction(W['a'],W['d'],W['af'],W['dh'],t,policy)
                assert all(np.array_equal(i,j) for i,j in zip(p,v))
    assert np.max(np.ptp(V[:,:,:2,:],axis=0))<1e-10
    assert np.min(C[C.accepted.eq(1)].physical)==1
    assert C.relax.sum()==C.solver_flag.sum()==0
    print('Verified',len(r)*len(POLICIES),'accepted replays, forecasts, fixed calls, EV service, physical screens and balances.')

if __name__=='__main__':
    import sys
    if '--check' in sys.argv:verify()
    elif '--diagnose' in sys.argv:
        _,r,W=sample()
        diagnostic(pd.read_csv(OUT/'mpc13.csv',dtype={'arm':str}),r,W)
    else:main()
