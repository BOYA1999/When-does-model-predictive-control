"""R5 | Conditional and historical JPL B6E3 validation on modified 13-node feeder.
Run python risk13.py for complete rescheduling, or --check for a saved-action replay.
"""
import os, sys, time
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k]='1'
from mpc13 import np,pd,cp,sample,prepare13,prediction,pw,flow,LP,linearize,control,replay,OUT

LABELS=['frozen','static','lagged','risk','first']
TOLS=[0,1,1000] # W
def data():
    raw,selected,W=sample()
    ix=np.flatnonzero(selected.arm=='63')
    R=selected.iloc[ix].reset_index(drop=True)
    U=raw.loc[raw.arm=='63'].copy()
    W={k:v[ix] for k,v in W.items()}
    assert len(U)==2*2*2*68 and len(R)==233
    assert np.max(abs(W['h'][:,3:]))<1e-8
    ix=R['info'].eq('past').values
    for k in ['f','h']:assert np.max(abs(W[k][ix]))<1e-8
    audits=pd.read_csv(OUT/'joint13_audit.csv').set_index('control_row').loc[R.r2row]
    assert (audits.passed==1).all() and np.array_equal(audits.idx,R.idx)
    assert np.allclose(audits.shifted_kWh.values*R.alpha,1000*W['f'].sum((1,2)),atol=1e-6)
    return U,R,W

def head(a,d):
    p=pw(d.reshape(-1,4))
    return flow(a.ravel(),p,p*0)['head'].reshape(a.shape)

def predicted(A,D,af,dh,t):
    """Accept only completed hours of actual inputs. Return projected baseline and headroom."""
    assert A.shape[1]==D.shape[1]==t
    a,d=prediction(A,D,af,dh,t,'lagged')
    p=head(np.column_stack([A,a]),np.concatenate([D,d],1))
    return p[:,t:],p.max(1,keepdims=True)-p[:,t:]

def calibration(R,verify=False):
    """For each t and future s compute q90 using only dates [i-28,i)."""
    margins=np.zeros((len(R),5,6))
    caps=np.zeros_like(margins)
    for (y,info),rows in R.groupby(['y','info']):
        ids,cap,a,d,af,dh,z,zh,H,FH=prepare13(y,info)
        pos=np.array([list(ids).index(i) for i in rows.idx])
        assert np.all((pos>=56)&(pos<90))
        n=pos-28
        hist=n[:,None]-28+np.arange(28)
        assert np.all(hist<n[:,None]) and np.min(hist)>=0
        a,d,af,dh=a[28:],d[28:],af[28:],dh[28:]
        # Solve per day, independent of later samples' iteration counts.
        real=np.vstack([head(a[j:j+1],d[j:j+1]) for j in range(len(a))])
        h0=real.max(1,keepdims=True)-real
        for t in range(2,7):
            daily=[predicted(a[j:j+1,:t],d[j:j+1,:t],af[j:j+1],dh[j:j+1],t) for j in range(len(a))]
            PH,HP=map(np.vstack,zip(*daily))
            err=HP-h0[:,t:]
            q=np.maximum(0.,np.quantile(err[hist],.90,axis=1))
            b=PH[n]+np.maximum(0.,HP[n]-q)
            if verify:
                # Direct historical reconstruction with future and current suffix removed.
                for kk,origin in enumerate(n):
                    j=slice(origin-28,origin+1)
                    pp,hh=predicted(a[j,:t],d[j,:t],af[j],dh[j],t)
                    actual=head(a[origin-28:origin],d[origin-28:origin])
                    gap=actual.max(1,keepdims=True)-actual[:,t:]
                    alt=np.maximum(0.,np.quantile(hh[:-1]-gap,.9,axis=0))
                    assert np.max(abs(q[kk]-alt))<1e-8
                    assert np.max(abs(b[kk]-pp[-1]-np.maximum(0.,hh[-1]-alt)))<1e-8
            margins[rows.index,t-2,t-2:]=q
            caps[rows.index,t-2,t-2:]=b
    assert np.isfinite(caps).all() and np.isfinite(margins).all()
    return caps,margins

class FirstLP(LP):
    def __init__(self):
        super().__init__(6)
        self.ceiling=cp.Parameter(nonneg=True)
        self.problem=cp.Problem(self.problem.objective,self.problem.constraints+
            [cp.sum(self.c[0])<=self.ceiling])

def risk_step(a,d,E,model,cap,limit=None):
    n,T=a.shape
    assert np.min(E)>=-1e-7 and np.max(E-.2*T)<1e-7 and T>1
    E=np.clip(E,0,.2*T)
    ub=np.clip(.38*.97-d,0,.2)
    relaxed=ub.sum(1)<E
    ub=np.where(relaxed[:,None,:],.2,ub)
    # Site-specific repayment may force a minimum at the first hour.
    required=np.maximum(0.,E-ub[:,1:].sum(1)).sum(1)
    if limit is not None:limit=np.maximum(required,limit)
    z=np.tile(E[:,None,:]/T,(1,T,1))
    flags=np.zeros(n,int)
    for _ in range(2):
        H,G=linearize(a,d,z)
        for i in range(n):
            if limit is not None:model.ceiling.value=limit[i]
            z[i],obj,flag=model.solve(E[i],ub[i],H[i]-cap[i],G[i])
            flags[i]+=flag
    if limit is not None:assert np.max(z[:,0].sum(1)-limit)<1e-7
    return z,relaxed.sum(1),flags,required

def runrisk(W,caps,models,first_model=None):
    A,D,AF,DH=[W[k] for k in ['a','d','af','dh']]
    E=W['b'].sum(1)/.9
    sched=W['c'].copy()
    steps=[];relax=np.zeros(len(E),int);flags=relax.copy()
    for t in range(2,7):
        tic=time.perf_counter()
        a,d=prediction(A[:,:t],D[:,:t],AF,DH,t,'lagged')
        d=d+W['h'][:,t-2:]
        m=caps[:,t-2,t-2:]
        z,r,f,lower=risk_step(a,d,E,models[8-t],m)
        flags+=f
        if t==2:
            proposal=z[:,0].sum(1)
            limit=np.maximum(lower,.5*proposal)
            if first_model is not None:
                z,r,f,_=risk_step(a,d,E,first_model,m,limit)
                flags+=f
        sched[:,t-2]=z[:,0]
        E-=z[:,0]
        relax+=r
        steps.append(time.perf_counter()-tic)
    # Final hour has no independent decision.
    sched[:,5]=np.clip(E,0.,.2)
    return sched,relax,flags,proposal,limit,steps

def evaluate_policy(U,R,W,c,tag,relax,flags):
    v,X=replay(W,c,R)
    v['policy']=tag
    v['solver_flags']=flags
    v['relax']=relax
    v['first_MW']=c[:,0].sum(1)
    v['rise18_MW']=X[:,2,0]-v.peak
    v['later_MW']=X[:,3:,0].max(1)-v.peak
    v['new_at_18']=v.rise18_MW>0.
    v['new_only_later']=(v.rise18_MW<=0.)&(v.later_MW>0.)
    v=pd.concat([v,U[U.accepted==0].assign(policy=tag,success=0)],ignore_index=True)
    for tol in TOLS:
        v['pass_'+str(tol)+'W']=((v.accepted==1)&(v.physical==1)&(v.rise<=tol*1e-6)&
                                   (v.delivery>=v.request-1e-7)).astype(int)
    return v.sort_values('case'),X

def solve():
    U,R,W=data()
    start=time.perf_counter()
    cap,margin=calibration(R)
    cal=time.perf_counter()-start
    print('Calibration',cal,flush=True)
    models={t:LP(t) for t in range(1,7)}
    new={t:LP(t) for t in range(2,7)}
    upper=FirstLP()
    rows=[];controls=[];timing=[]
    for tag in LABELS:
        tic=time.perf_counter()
        steps=[]
        if tag in LABELS[:3]:
            c,r,f,_=control(W,tag,models)
        else:
            c,r,f,proposal,limit,steps=runrisk(W,cap,new,upper if tag=='first' else None)
            if tag=='risk':unprotected=proposal.copy()
            else:
                print('first proposal differences MW',abs(unprotected-proposal).max(),flush=True)
                assert abs(unprotected-proposal).max()<1e-7
        elapsed=time.perf_counter()-tic
        timing.append(dict(policy=tag,accepted=len(R),elapsed_s=elapsed,ms_per_case=elapsed*1e3/len(R),
            calibration_s=cal if tag in ('risk','first') else 0.,
            **{'ms_hour_'+str(18+i):tm*1e3/len(R) for i,tm in enumerate(steps)}))
        v,X=evaluate_policy(U,R,W,c,tag,r,f)
        print(tag,len(R),elapsed,'flags',f.sum(),'restored caps',r.sum(),flush=True)
        rows.append(v);controls.append(c)
    np.savez_compressed(OUT/'risk13_controls.npz',case=R.case.values,r2row=R.r2row.values,
        policy=np.array(LABELS),cnew=np.stack(controls),caps=cap,margins=margin,proposal=proposal,limit=limit)
    pd.concat(rows,ignore_index=True).to_csv(OUT/'risk13.csv',index=False)
    pd.DataFrame(timing).to_csv(OUT/'risk13_time.csv',index=False)

def summarize(v):
    rows=[]
    for (info,req,method,policy),k in v.groupby(['info','request','method','policy']):
        assert len(k)==68 and k.idx.nunique()==34
        z=k[k.accepted==1]
        r=z.rise*1000
        for t in TOLS:
            count=int(z['pass_'+str(t)+'W'].sum())
            prior=z.rise18_MW>t*1e-6
            later=(~prior)&(z.later_MW>t*1e-6)
            rows.append(dict(info=info,request_kW=int(req*1e3),method=method,policy=policy,tol_W=t,
                N=len(k),accepted=len(z),accept_dates=z.idx.nunique(),passed=count,mean_credit_kW=1000*req*count/len(k),
                success_pct_accepted=100*count/len(z),over_total=int((r>t/1000).sum()),
                over_18=prior.sum(),over_later_only=later.sum(),over_50kW=(r>50).sum(),
                physical_fail=int((z.physical==0).sum()),mean_positive_kW=r.clip(lower=0).mean(),
                p95_kW=r.quantile(.95),worst_kW=r.max(),first_mean_kW=z.first_MW.mean()*1e3,
                near_boundary=((r>0)&(r<=.001)).sum()))
    S=pd.DataFrame(rows)
    S.to_csv(OUT/'risk13_summary.csv',index=False)
    assert (S.over_18+S.over_later_only==S.over_total).all()
    # Calendar resampling uses both backgrounds for the same 34 JPL dates.
    gen=np.random.default_rng(1307)
    I=((gen.integers(0,34,size=(10000,5,1))+np.arange(7))%34).reshape(10000,-1)[:,:34]
    counts=np.bincount((I+np.arange(len(I))[:,None]*34).ravel(),minlength=len(I)*34).reshape(-1,34)
    w=np.repeat(counts,2,axis=1)
    assert np.all(w.sum(1)==68)
    A=[]
    for (info,req),k in v.groupby(['info','request']):
        cols=['idx','y']
        q={(m,p):g.sort_values(cols).reset_index(drop=True) for (m,p),g in k.groupby(['method','policy'])}
        assert all(np.array_equal(t[cols],q['joint','lagged'][cols]) for t in q.values())
        assert np.unique(q['joint','lagged'].idx,return_counts=True)[1].min()==2
        comp=[]
        for m in ['joint','q90']:
            for p0,p1 in [('frozen','lagged'),('static','lagged'),('lagged','risk'),('risk','first'),('lagged','first'),('frozen','first')]:
                comp.append((m,p0,m,p1))
        for p in LABELS:comp.append(('joint',p,'q90',p))
        for p in ('risk','first'):
            comp.append(('joint','lagged','q90',p))
            comp.append(('joint','static','q90',p))
        for m0,p0,m1,p1 in comp:
            a,b=q[m0,p0],q[m1,p1]
            common=((a.accepted==1)&(b.accepted==1)).to_numpy()
            for tol in TOLS:
                col='pass_'+str(tol)+'W'
                change=(b[col]-a[col]).to_numpy()
                for pool,ix in [('all',np.ones(68,bool)),('matched',common)]:
                    weights=w[:,ix];den=weights.sum(1);valid=den>0
                    def ci(d):
                        ratio=weights[valid]@d[ix]/den[valid]
                        return np.quantile(ratio,[.025,.975])
                    power=change*req*1000
                    lo,hi=ci(power)
                    first_delta=100*((b.rise18_MW>tol*1e-6).astype(int)-(a.rise18_MW>tol*1e-6).astype(int)).to_numpy()
                    later_delta=100*(((b.rise18_MW<=tol*1e-6)&(b.later_MW>tol*1e-6)).astype(int)-
                                     ((a.rise18_MW<=tol*1e-6)&(a.later_MW>tol*1e-6)).astype(int)).to_numpy()
                    large_delta=100*((b.rise>.05).astype(int)-(a.rise>.05).astype(int)).to_numpy()
                    row=dict(info=info,request_kW=int(req*1e3),tol_W=tol,ref=m0+'_'+p0,test=m1+'_'+p1,pool=pool,N=ix.sum(),
                       valid=valid.sum(),ref_passed=a[col][ix].sum(),test_passed=b[col][ix].sum(),
                       gained=(change[ix]>0).sum(),lost=(change[ix]<0).sum(),
                       gain_kW=power[ix].mean(),lo_kW=lo,hi_kW=hi)
                    for label,d in [('first_pp',first_delta),('later_pp',later_delta),('large_pp',large_delta)]:
                        row[label]=d[ix].mean();row['lo_'+label],row['hi_'+label]=ci(d)
                    A.append(row)
    P=pd.DataFrame(A)
    P.to_csv(OUT/'risk13_pairs.csv',index=False)
    print(S.query('request_kW==500 and info=="known" and tol_W==0').round(3).to_string(index=False))
    print(P.query('request_kW==500 and info=="known" and tol_W==0 and pool=="all" and test.str.endswith("first")',engine='python').round(3).to_string(index=False))

def verify():
    U,R,W=data()
    v=pd.read_csv(OUT/'risk13.csv',dtype={'arm':str},float_precision='round_trip')
    assert len(v)==len(U)*5
    assert not v.duplicated(['case','policy']).any()
    assert (v.groupby('case').delivery.nunique()<=1).all()
    with np.load(OUT/'risk13_controls.npz') as f:Z=dict(f)
    assert np.array_equal(Z['case'],R.case) and np.array_equal(Z['r2row'],R.r2row)
    assert list(Z['policy'])==LABELS
    caps,margins=calibration(R,verify=True)
    assert np.max(abs(caps-Z['caps']))<1e-8 and np.max(abs(margins-Z['margins']))<1e-8
    h=Z['cnew'][LABELS.index('risk'),:,0].sum(1)
    assert abs(h-Z['proposal']).max()<1e-7
    assert np.max(Z['cnew'][LABELS.index('first'),:,0].sum(1)-Z['limit'])<1e-7
    a,d=prediction(W['a'][:,:2],W['d'][:,:2],W['af'],W['dh'],2,'lagged')
    ub=np.clip(.38*.97-d-W['h'],0,.2)
    minimum=np.maximum(0,W['b'].sum(1)/.9-ub[:,1:].sum(1)).sum(1)
    assert np.max(abs(Z['limit']-np.maximum(minimum,.5*Z['proposal'])))<1e-9
    X=[];rows=[]
    for k,tag in enumerate(LABELS):
        subset=v[v.policy==tag].sort_values('case')
        dispatched=subset[subset.accepted==1].set_index('case').loc[R.case]
        tab,Y=evaluate_policy(U,R,W,Z['cnew'][k],tag,dispatched.relax.to_numpy(),dispatched.solver_flags.to_numpy())
        for col in tab.columns:
            if col in ('policy','method','info','arm','new_at_18','new_only_later'):
                assert tab[col].fillna('missing').tolist()==subset[col].fillna('missing').tolist()
            else:np.testing.assert_allclose(tab[col],subset[col],atol=1e-9,rtol=0,equal_nan=True)
        X.append(Y[:,:2])
        rows.append(dict(policy=tag,accepted=len(dispatched),flags=int(dispatched.solver_flags.sum()),
            relaxed=int(dispatched.relax.sum()),raised=int((minimum>.5*h+1e-7).sum()) if tag=='first' else 0,
            vmin=dispatched.vmin.min(),vmax=dispatched.vmax.max(),vuf=dispatched.vuf.max(),
            headA=dispatched.headA.max(),util=dispatched.util.max(),max_debt_MWh=dispatched.debt_err.max(),
            max_ev_MWh=dispatched.balance.max(),max_cut_MWh=dispatched.cut_err.max(),
            max_power_residual_MW=dispatched.hourly_error.max(),
            subwatt_positive=((dispatched.rise>0)&(dispatched.rise<=1e-6)).sum()))
    assert np.max(np.ptp(np.stack(X),axis=0))<1e-9
    assert v[v.accepted==1].physical.eq(1).all()
    old=pd.read_csv(OUT/'mpc13.csv')
    old=old[(old.arm==63)&(old.accepted==1)&old.policy.isin(LABELS[:3])]
    z=v[v.accepted==1].merge(old,on=['case','policy'],validate='one_to_one',suffixes=('_new','_old'))
    assert len(z)==3*len(R)
    assert abs(z.rise_new-z.rise_old).max()<1e-7
    print('R3 maximum peak difference (MW)',abs(z.rise_new-z.rise_old).max())
    for t in TOLS:
        mismatch=((z.rise_new<=t*1e-6)!=(z.rise_old<=t*1e-6))
        print('R3 count flips at',t,'W',mismatch.sum())
        assert not mismatch.any() or abs(z.rise_old[mismatch]).max()<1e-6
    checks=pd.DataFrame(rows)
    checks.to_csv(OUT/'risk13_checks.csv',index=False)
    print(checks.to_string(index=False))
    summarize(v)
    print('R5 phase, baseline, EV, prefix, upper limits and block comparisons verified.')

if __name__=='__main__':
    if '--check' not in sys.argv:solve()
    verify()
