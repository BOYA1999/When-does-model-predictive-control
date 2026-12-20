"""Paired changes on fixed commitments and lower bounds at realized inputs."""
from mpc import OUT,Grid,load,np,pd
from functools import lru_cache
def bounds():
    D=load();rows=[]
    for n in (33,69):
        g=Grid(n)
        sel=D['n']==n
        a,d,h,b,f,head=[D[k][sel] for k in ['a','d','h','b','f','head']]
        assert (d[:,2:]>=0).all()
        A=a[:,2:,None]*g.pq.real
        E=b.sum((1,2))/.9
        for fixed in [True,False]:
            loadP=A+((d[:,2:]+(h if fixed else 0))/.97)@g.H
            below=loadP@g.D
            floor=loadP.sum(2)+(below**2@g.z.real)/1.05**2
            for tol in [0,.001]:
                budget=head.max(1)[:,None]+tol-floor
                required=(E+(0 if fixed else f.sum((1,2))))/.97
                gap=required-budget.sum(1)
                rule=np.where(budget.min(1)<-1.e-7,'hour',np.where(gap>1.e-7,'energy','unresolved'))
                for k,i in enumerate(np.flatnonzero(sel)):
                    rows.append(dict(i=i,resource='B' if fixed else 'BE',tol=tol,hour_short_mw=-budget[k].min(),energy_short_mwh=gap[k],screen=rule[k]))
    return pd.DataFrame(rows)
@lru_cache(None)
def w(y):
    rng=np.random.default_rng(310700+y)
    T,B,L=309,10000,7
    starts=rng.integers(T-L+1,size=(B,(T+L-1)//L))
    ix=(starts[:,:,None]+np.arange(L)).reshape(B,-1)[:,:T]
    return np.bincount((ix+np.arange(B)[:,None]*T).ravel(),minlength=B*T).reshape(B,T).astype(float)
def paired(t,pol,ref,tol):
    u=t[t.policy==pol].sort_values('i')
    v=t[t.policy==ref].sort_values('i')
    assert (u.i.values==v.i.values).all()
    ok=lambda a:((a.rise.to_numpy()<=tol)&(a.electrical.to_numpy()==1)).astype(int)
    P,R=ok(u),ok(v);diff=P-R
    tail=(u.rise.to_numpy()>.05)*1-(v.rise.to_numpy()>.05)*1
    risk=(np.maximum(0,u.rise.to_numpy())-np.maximum(0,v.rise.to_numpy()))*1000
    T=pd.DataFrame(dict(y=u.y,day=u.day,eligible=1,delta=diff,tail=tail,risk=risk))
    stats=sum(w(y)@sub.groupby('day')[['eligible','delta','tail','risk']].sum().reindex(range(57,366),fill_value=0).to_numpy() for y,sub in T.groupby('y'))
    z=stats[stats[:,0]>0]
    ci=np.quantile((z[:,1:]/z[:,:1])*[100,100,1],[.025,.975],axis=0)
    return dict(comparison=ref,policy=pol,tol_kW=tol*1000,accepted=len(P),control_ok=R.sum(),policy_ok=P.sum(),rescued=(diff==1).sum(),lost=(diff==-1).sum(),
        pp=diff.mean()*100,lo=ci[0,0],hi=ci[1,0],d50_pp=tail.mean()*100,d50lo=ci[0,1],d50hi=ci[1,1],excess_delta_kW=risk.mean(),xlo=ci[0,2],xhi=ci[1,2],draws=len(z))
def main():
    m=pd.read_csv(OUT/'mpc.csv')
    b=pd.read_csv(OUT/'both_mpc.csv');b['policy']='dual_'+b.policy
    z=pd.read_csv(OUT/'sensitivity.csv')
    x=pd.concat([m,b,z],ignore_index=True)
    assert len(x)==17675+6488+1270
    B=bounds();B.to_csv(OUT/'mpc_bound.csv',index=False)
    un=x.merge(B[B.tol==.001],on='i')
    un=un[un.policy.str.startswith('dual_')==un.resource.eq('BE')]
    assert not ((un.success==1)&(un.screen!='unresolved')).any()
    assert not ((x[x.rise<=.001].electrical==0)&(x[x.rise<=.001].success==1)).any()
    print(un[un.policy.isin(['perfect','dual_perfect'])].groupby(['method','request','policy','screen']).success.agg(['size','sum']))
    stats=[];pairs=[]
    for (method,req),g in x.groupby(['method','request']):
        for y in [0,20,22]:
            t=g if not y else g[g.y==y]
            label=dict(method=method,request=req,y=y)
            for policy,p in t.groupby('policy'):
                over=p.rise*1000
                stats.append(dict(**label,policy=policy,n=len(p),pass0=((over<=0)&(p.electrical==1)).sum(),pass1=p.success.sum(),over1=(over>1).sum(),over10=(over>10).sum(),over50=(over>50).sum(),invalid=(p.electrical==0).sum(),median=over.median(),p95=over.quantile(.95),mean_pos=over.clip(lower=0).mean(),moved=p.reallocated.mean()*1000,flags=p['flags'].sum(),fallback=p.fallback.sum()))
            for pol,ref in [('lag','frozen'),('lag','static'),('lag','refresh'),('now','lag'),('perfect','frozen'),('dual_lag','frozen'),('dual_lag','lag'),('dual_lag','dual_static'),('dual_perfect','perfect'),('lag30','frozen'),('lag100','frozen')]:
                if pol not in t.policy.values:continue
                for tau in [0,.001]:
                    pairs.append(dict(**label,**paired(t,pol,ref,tau)))
    A=pd.DataFrame(stats);P=pd.DataFrame(pairs)
    A.to_csv(OUT/'mpc_summary.csv',index=False);P.to_csv(OUT/'mpc_pairs.csv',index=False)
    print(P[(P.y==0)&(P.method=='joint')&(P.request==.5)][['policy','comparison','tol_kW','control_ok','policy_ok','rescued','lost','pp','lo','hi']].round(3).to_string(index=False))
    print(A[(A.y==0)&(A.method=='joint')&(A.request==.5)].round(3).to_string(index=False))
if __name__=='__main__':main()
