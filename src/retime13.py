"""Conditional joint retiming after fixing session-level deferrals.
Use --raw DIR1 DIR2 DIR3 for the independent full individual-flow pass.
Default mode reproduces the aggregate controls from aggregate conditional cuts.
"""
import argparse
from mpc13 import *
from sessions import load,calendar
from check_cars import flow as schedule_flow, audit
S,U=cuts()
NAMES=['static','lagged','current','perfect']
def masks(T):
    return U[:2**T-1,6-T:]
def resample():
    _,r,w=sample()
    j=(r['info']=='known')&(r.method=='joint')
    rec=r[j].reset_index(drop=True)
    assert not rec.empty
    return rec,{k:v[j] for k,v in w.items()}

class Individual:
    """Temporary per-session memory. Only aggregated subset capacities leave the process."""
    def __init__(self,raw,R,W):
        raw_groups={}
        days=pd.read_csv('input/ev_days.csv')
        for i,(key,group,p,spare,start,end) in enumerate(calendar(raw)):
            if i in set(R.idx):
                assert key==tuple(days.loc[i,['site','date','ref']])
                raw_groups[i]=[(p[group==s,:2].copy(),spare[group==s].copy()) for s in range(4)]
        self.assignment=[]
        self.audit=np.zeros((len(R),5))
        for i,row in R.iterrows():
            sub=[]
            cutoff=int(row.arm[-1])
            for site,(b,u) in enumerate(raw_groups[row.idx]):
                cap=u.copy()
                cap[:,cutoff:]=0.
                f=1000*W['f'][i,:,site];h=1000*W['h'][i,:,site]
                chosen=schedule_flow(b,cap,f,h)
                e=chosen[:,:2].sum(1)
                self.audit[i,0]=max(self.audit[i,0],np.max(abs(chosen.sum(0)-np.r_[f,h])))
                self.audit[i,1]=max(self.audit[i,1],np.max(chosen[:,:2]-b,initial=0.))
                sub.append((e,cap))
            self.assignment.append(sub)
    def capacity(self,T):
        # Right-hand sides for remaining EV debt and occupied plugs by future-hour subsets.
        out=np.zeros((len(self.assignment),2**T-1,4))
        for i,sites in enumerate(self.assignment):
            for s,(e,cap) in enumerate(sites):
                out[i,:,s]=np.minimum(e[:,None],cap[:,-T:]@masks(T).T).sum(0)/1000
        return out
    def commit(self,H,whole):
        # Construct a feasible return over all remaining hours using the current plan.
        # Only the implemented portion is debited. No previous car action can change.
        T=H.shape[1]
        for i,sites in enumerate(self.assignment):
            for s,(debt,cap) in enumerate(sites):
                b=np.column_stack([debt,0*debt])
                u=cap.copy();u[:,:6-T]=0.
                ret=np.r_[np.zeros(6-T),1000*H[i,:,s]]
                req=np.array([debt.sum(),0.])
                allocation=schedule_flow(b,u,req,ret)
                self.audit[i,2]=max(self.audit[i,2],abs(allocation.sum(0)-np.r_[req,ret]).max())
                self.audit[i,3]=max(self.audit[i,3],np.max(allocation[:,2:]-u,initial=0.))
                part=allocation[:,2:].sum(1) if whole else allocation[:,-T]
                debt[:]=np.maximum(0.,debt-part)
                if T==1 or whole:
                    self.audit[i,4]=max(self.audit[i,4],debt.sum())
        assert self.audit.max()<1.e-4, self.audit.max()

class Joint:
    def __init__(self,T):
        self.T=T
        self.g=cp.Parameter((T,4)); self.off=cp.Parameter(T)
        self.peak=P=cp.Variable(); self.c=c=cp.Variable((T,4));self.h=h=cp.Variable((T,4))
        self.cap=cp.Parameter((T,4))
        self.ev=cp.Parameter((2**T-1,4))
        self.e=cp.Parameter(4);self.ec=cp.Parameter(4)
        constraints=[c>=0,c<=.2,h>=0,h<=.14,c+h<=self.cap,
            cp.sum(c,axis=0)==self.e,cp.sum(h,axis=0)==self.ec,
            masks(T)@h<=self.ev,self.off+cp.sum(cp.multiply(self.g,c+h),axis=1)<=P]
        self.problem=cp.Problem(cp.Minimize(P+1e-4*cp.sum_squares(c)),constraints)
    def solve(self,e,ec,ev,cap,H,G):
        self.e.value=e;self.ec.value=ec
        self.ev.value=ev;self.cap.value=cap
        self.off.value=H;self.g.value=G
        self.problem.solve(solver=cp.CLARABEL,tol_feas=1.e-10,tol_gap_rel=1.e-10,tol_gap_abs=1.e-10,max_iter=180)
        if self.problem.status not in ['optimal','optimal_inaccurate']:raise RuntimeError(self.problem.status)
        return np.clip(self.c.value,0,.2),np.clip(self.h.value,0,.14),int(self.problem.status!='optimal')

def residual_caps(original,f,past,T,arms):
    # Minimize out the three S choices and already committed prefixes of the 63 U masks.
    residual=original+(1-S)@f-U[:,:6-T]@past
    n=len(f)
    rhs=residual.reshape(n,3,63,4).min(1)
    rhs=np.concatenate([np.zeros((n,1,4)),rhs],axis=1)
    rhs=rhs.reshape(n,2**(6-T),2**T,4).min(1)[:,1:]
    late=masks(T)[:,:max(0,T-3)].sum(1)==0
    rhs[(arms=='63')[:,None]&late[None,:]]=0.
    return rhs

def retime(R,W,policy,models,original,raw,cache):
    a,d,af,dh=[W[k] for k in ['a','d','af','dh']]
    n=len(R)
    c=W['c'].copy()
    h=W['h'].copy()
    f=W['f']
    debt=W['b'].sum(1)/.90
    flags=np.zeros(n,int)
    history={}
    percar=None if raw is None else Individual(raw,R,W)
    for t in range(2,8):
        T=8-t
        stop={'static':0,'lagged':t,'current':t+1,'perfect':8}[policy]
        A,D=prediction(a[:,:stop],d[:,:stop],af,dh,t,policy)
        key=policy+str(T)
        conditional=percar.capacity(T) if percar is not None else cache[key]
        history[key]=conditional
        prior=h[:,:6-T]
        rhs=residual_caps(original,f,prior,T,R.arm.values)
        rhs=np.maximum(0,np.minimum(rhs,conditional))
        B=np.clip(debt-c[:,:6-T].sum(1),0,.2*T)
        V=np.maximum(0,f.sum(1)-prior.sum(1))
        upper=.38*.97-D
        cv=np.repeat(B[:,None,:]/T,T,axis=1)
        hv=np.repeat(V[:,None,:]/T,T,axis=1)
        if T>1:
            for k in range(2):
                off,g=linearize(A,D,cv+hv)
                for i in range(n):
                    cv[i],hv[i],flag=models[T].solve(B[i],V[i],rhs[i],upper[i],off[i],g[i])
                    flags[i]+=flag
        assert np.max(cv+hv-upper)<1.e-7
        assert np.max(masks(T)@hv-rhs)<1.e-7
        whole=policy in ('static','perfect')
        if percar is not None:percar.commit(hv,whole)
        if whole:
            c=cv;h=hv
            break
        c[:,6-T]=cv[:,0];h[:,6-T]=hv[:,0]
    return c,h,flags,history,None if percar is None else percar.audit

def summarise(df):
    base=pd.read_csv(OUT/'mpc13.csv',dtype={'arm':str})
    base=base[base.accepted.eq(1)].set_index(['case','policy'])
    reports=[]
    for (arm,r,p),x in df.groupby(['arm','request','policy']):
        orig=base.loc[[(i,p) for i in x.case]]
        froz=base.loc[[(i,'frozen') for i in x.case]]
        for kw in [.001,.5,1.,10.,50.]:
            suc=x.rise.values<=kw/1000
            evt=orig.rise.values<=kw/1000
            fr=froz.rise.values<=kw/1000
            reports.append(dict(arm=arm,request=r,policy=p,tol_kW=kw,n=len(x),
                joint=suc.sum(),battery_only=evt.sum(),frozen=fr.sum(),
                vs_battery_gain=(suc&~evt).sum(),vs_battery_loss=(~suc&evt).sum(),
                vs_frozen_gain=(suc&~fr).sum(),vs_frozen_loss=(~suc&fr).sum(),
                decline_kW=(orig.rise.values-x.rise.values).mean()*1000,
                ev_moved_kWh=x.ev_moved.mean()*1000))
    z=pd.DataFrame(reports)
    z.to_csv(OUT/'retime13_summary.csv',index=False)
    print(z[z.tol_kW.isin([.001,1.])].round(4).to_string(index=False))

def run(paths):
    R,W=resample()
    with np.load('input/ev_aggregate.npz') as z:original=z['capacity'][R.idx.values]
    if paths:
        raw,_=load(paths);cache={}
    else:
        raw=None
        with np.load('input/retime13_caps.npz') as z:
            assert np.array_equal(z['case'],R.case)
            cache={k:z[k] for k in z.files}
    models={T:Joint(T) for T in range(2,7)}
    history={};data=[];controls=[];errors=[]
    for policy in NAMES:
        c,h,flags,hist,err=retime(R,W,policy,models,original,raw,cache)
        history.update(hist)
        r,V=replay(dict(W,h=h),c,R)
        r['policy']=policy
        r['solver_flag']=flags
        r['ev_moved']=abs(h-W['h']).sum((1,2))*.5
        r['success1W']=((r.rise<=.000001)&(r.physical==1)).astype(int)
        data.append(r)
        controls.append(dict(c=c,h=h,f=W['f'],b=W['b'],idx=r.idx.values,arm=r.arm.values.astype(str),
                             n=np.full(len(r),13),y=r.y.values,case=r.case.values,
                             policy=np.full(len(r),policy),replayed=V))
        print(policy,len(r),r.success.sum(),r.success1W.sum(),flags.sum(),flush=True)
        if err is not None:
            out=pd.DataFrame(err,columns=['activation_kWh','activation_cap_kWh','projection_kWh','connected_cap_kWh','unpaid_kWh'])
            out['case']=r.case;out['policy']=policy
            errors.append(out)
    df=pd.concat(data,ignore_index=True)
    assert df.physical.min()==1
    assert df.groupby('case').delivery.nunique().max()==1
    assert df.debt_err.max()<1.e-7 and df.balance.max()<1.e-7
    print(df[['vmin','vmax','vuf','headA','util','cut_err','balance','debt_err']].agg(['min','max']).T.to_string())
    df.to_csv(OUT/'retime13.csv',index=False)
    np.savez_compressed(OUT/'retime13_controls.npz',**{k:np.concatenate([z[k] for z in controls]) for k in controls[0]})
    if raw is not None:
        np.savez_compressed('input/retime13_caps.npz',case=R.case.values,**history)
        pd.concat(errors,ignore_index=True).to_csv(OUT/'retime13_online_checks.csv',index=False)
        audit(paths,prefix='retime13')
    summarise(df)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',nargs=3)
    run(parser.parse_args().raw)
