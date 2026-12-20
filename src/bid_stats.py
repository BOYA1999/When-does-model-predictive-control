"""Mean credited kW with refusals counted as zero. Paired block resampling uses the full calendar."""
from bids import pd,np,OUT,cohort,BIDS,K,policies
from mpc_stats import w
from functools import lru_cache
ALL=policies+['oracle']
def interval(x):
    return np.quantile(x,[.025,.975]) if len(x) else [np.nan]*2
def weight(t):
    # One draw uses identical calendar weights on both feeders and all policies.
    W=np.hstack([w(y)[:,t.loc[t.y==y,'day'].to_numpy()-57] for y in sorted(t.y.unique())])
    assert t.y.is_monotonic_increasing
    return W
def matrix(data,q):
    u=data.pivot(index=K+['bid'],columns='policy',values=q)[ALL]
    return u
def fixed_rows(t,tab,tol):
    X=matrix(tab,'qualified')
    jobs=[]
    for req in BIDS:
        r=np.full(len(t),req)
        jobs.append((str(req),r,r))
    for percent in [50,70,80,90,100]:
        rule=lambda v:(np.floor(v*percent/5)*50).astype(int).to_numpy()
        jobs.append(('floor'+str(percent),rule(t.joint),rule(t.oracle)))
    steps=[]
    for label,req,ref in jobs:
        def get(R):
            ix=pd.MultiIndex.from_frame(t[K].assign(bid=R))
            return X.reindex(ix).to_numpy(float)
        a=get(req)
        a[:,-1]=get(ref)[:,-1]
        valid=(req>0)&(t.joint.to_numpy()>=req/1000)
        full=(ref>0)&(t.oracle.to_numpy()>=ref/1000)
        assert np.array_equal(np.isfinite(a[:,:4]),np.tile(valid[:,None],(1,4)))
        assert np.array_equal(np.isfinite(a[:,4]),full)
        credit=np.nan_to_num(a)*np.column_stack([req]*4+[ref])
        d=t[K].copy()
        d['rule']=label;d['tol_W']=tol;d['requested_kW']=req;d['oracle_request_kW']=ref
        d['accepted']=valid.astype(int);d['oracle_accepted']=full.astype(int)
        d[ALL]=credit
        steps.append(d)
    return pd.concat(steps,ignore_index=True)
def summary(g,W):
    x=g[ALL].to_numpy()
    yes=x>0
    f,s,m,p,o=x.T
    counts=np.sum(yes,axis=0)
    row=dict(N=len(g),accepted=int(g.accepted.sum()),oracle_accepted=int(g.oracle_accepted.sum()),mean_request_kW=(g.requested_kW*g.accepted).mean())
    for j,name in enumerate(ALL):
        row[name+'_count']=counts[j]
        row[name+'_kW']=x[:,j].mean()
    z=(W@x)/W.sum(1)[:,None]
    for j,name in enumerate(['frozen','static']):
        delta=m-x[:,j]
        row['rescued_'+name]=int((delta>0).sum());row['lost_'+name]=int((delta<0).sum())
        dd=z[:,2]-z[:,j]
        col='gain_'+name
        row[col]=delta.mean()
        row[col+'_lo'],row[col+'_hi']=interval(dd)
        for jj,tag in [(3,'recovery'),(4,'full')]:
            b=x[:,jj]-x[:,j]
            col='pct_'+tag+'_'+name
            row[col]=100*delta.sum()/b.sum() if b.sum()>0 else np.nan
            denom=z[:,jj]-z[:,j]
            keep=denom>1.e-12
            row[col+'_draws']=int(keep.sum())
            row[col+'_lo'],row[col+'_hi']=interval(100*dd[keep]/denom[keep])
    row['mpc_outside_perfect']=int(((m>0)&(p==0)).sum())
    row['static_outside_perfect']=int(((s>0)&(p==0)).sum())
    row['frozen_outside_perfect']=int(((f>0)&(p==0)).sum())
    return row
def main():
    u=cohort().sort_values(['y','day','n']).reset_index(drop=True)
    b=pd.read_csv(OUT/'bid_outcomes.csv')
    groups=[];profiles=[];risk=[]
    for tol in [0,1,1000]:
        b['qualified']=((b.electrical==1)&(b.rise<=tol/1e6)&(b.delivery>=b.bid/1e3-1e-8)).astype(int)
        v=fixed_rows(u,b,tol)
        if tol==0:v.to_csv(OUT/'bid_credits.csv',index=False)
        for y in (0,20,22):
            pick=lambda x:x[x.y==y] if y else x
            t=pick(u)
            W=weight(t)
            for label,g in pick(v).groupby('rule',sort=False):
                assert (g[K].to_numpy()==t[K].to_numpy()).all()
                groups.append(dict(y=y,tol_W=tol,rule=label,**summary(g,W)))
            for (r,p),q in pick(b).groupby(['bid','policy']):
                risk.append(dict(y=y,tol_W=tol,bid=r,policy=p,accepted=len(q),ok=q.qualified.sum(),
                    inc=(q.rise>tol/1e6).sum(),inc50=(q.rise>.05).sum(),electrical_fail=(q.electrical==0).sum(),
                    p95_kW=q.rise.quantile(.95)*1000,worst_kW=q.rise.max()*1000,positive_mean_kW=q.rise.clip(lower=0).mean()*1000))
    A=pd.DataFrame(groups)
    A.to_csv(OUT/'bid_summary.csv',index=False)
    pd.DataFrame(risk).to_csv(OUT/'bid_risk.csv',index=False)
    q=A[(A.y==0)&(A.tol_W==0)]
    print(q[['rule','accepted']+[p+'_count' for p in ALL]+['gain_frozen','gain_static','gain_static_lo','gain_static_hi','pct_recovery_static','pct_full_frozen','mpc_outside_perfect']].round(2).to_string(index=False))
    print(A[(A.rule=='500')&(A.tol_W==0)].round(4).T.to_string())
    print(q[q.rule.isin(['floor80','300','500'])].round(4).T.to_string())
    print(b.groupby('policy')[['flags','fallback']].sum())
    print('full planner max rise kW',1000*b[b.policy=='oracle'].rise.max())
if __name__=='__main__':main()
