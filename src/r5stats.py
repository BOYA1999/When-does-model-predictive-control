"""R5 paired inference by calendar and acceptance, including restarts and peak timing."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import numpy as np, pandas as pd,sys
from functools import lru_cache
OUT=Path('results')
keys=['y','day','n']
plan_code={'joint':'U','q90':'Q','recourse':'S'}
act_code={'static':'S','lag':'M','frozen':'F','risk':'R','first':'H','first25':'25','first75':'75'}
pairs=[('UF','UM'),('US','UM'),('UM','QM'),('QM','QR'),('QR','QH'),('UM','QH'),('UM','UR'),('UR','UH'),('UM','UH'),('UM','SM'),('SM','SR'),('SR','SH'),('SM','SH'),('UM','SH'),('QM','SM'),('QH','SH'),('QF','QH'),('UM','SR'),('SF','SH'),('UM','QF')]
@lru_cache(None)
def weights(y):
    rng=np.random.default_rng(310700+int(y))
    starts=rng.integers(303,size=(10000,45))
    idx=(starts[:,:,None]+np.arange(7)).reshape(10000,-1)[:,:309]
    return np.bincount((idx+np.arange(10000)[:,None]*309).ravel(),minlength=3090000).reshape(10000,309).astype(float)
def boots(cal,vals):
    z=pd.DataFrame(vals,index=cal)
    pooled=z.groupby(level=['y','day']).sum()
    return sum(weights(y)@pooled.loc[y].reindex(range(57,366),fill_value=0).to_numpy() for y in pooled.index.get_level_values(0).unique())
def data(prefix):
    plan=pd.read_csv(OUT/(prefix+'_plans.csv'))
    df=pd.read_csv(OUT/(prefix+'_outcomes.csv'))
    with np.load(OUT/(prefix+'_controls.npz')) as u:
        df['capmiss']=u['status'][:,5]==2
    df['code']=df.admit.map(plan_code)+df.policy.map(act_code)
    return plan,df
def quantify(sets,cal,z,label,tol):
    threshold=tol/1.e6
    stats=[];arms={}
    bid=label['bid']
    N=len(cal)
    for code,g in z.groupby('code'):
        full=g.set_index(keys).reindex(cal)
        admitted=full.i.notna()
        ok=(full.rise<=threshold)&(full.electrical==1)
        a=full.rise18>threshold
        late=(full.rise_after>threshold)&~a
        large=full.rise>.05
        assert np.array_equal((a|late).to_numpy(),(full.rise>threshold).to_numpy())
        accepted=admitted.sum();excess=g.rise*1e3
        stats.append(dict(**label,tol_W=tol,code=code,N=N,accepted=accepted,rejected=N-accepted,ok=ok.sum(),conditional=100*ok.sum()/accepted,credit=ok.sum()*bid/N,
              early=a.sum(),later=late.sum(),over=(a|late).sum(),large=large.sum(),
              invalid=(g.electrical==0).sum(),invalid_only=((g.rise<=threshold)&(g.electrical==0)).sum(),
              p95=excess.quantile(.95),worst=excess.max(),mean_pos=excess.clip(lower=0).mean(),
              capmiss=g.capmiss.sum(),conservative=(ok&~full.capmiss.eq(True)).sum(),
              charge18=1000*g.charge18.mean(),median_ms=g.ms.median(),p95_ms=g.ms.quantile(.95),
              flags=g['flags'].sum(),fallback=g.fallback.sum()))
        arms[code]=np.column_stack([admitted,ok,a,late,large]).astype(int)
    sets[0].extend(stats)
    if tol>0:return
    allpairs=pairs.copy()
    for a in ['U','Q','S']:allpairs.extend([(a+'R',a+'25'),(a+'R',a+'75')])
    fields=['gain_kW','early_pp','later_pp','large_pp']
    vals=[];dots=[]
    for ref,test in allpairs:
        if not {ref,test}<=arms.keys():continue
        R,T=arms[ref],arms[test]
        same=(R[:,0]*T[:,0])==1
        for pool,mask in [('all',np.ones(N,bool)),('matched',same)]:
            if not mask.any():continue
            diff=(T-R)[mask,1]
            x=np.column_stack((mask,(T[:,1:]-R[:,1:])*mask[:,None]))
            vals.append(x)
            dots.append(dict(**label,ref=ref,test=test,pool=pool,N=int(mask.sum()),accepted_both=same.sum(),ref_ok=R[mask,1].sum(),test_ok=T[mask,1].sum(),
                gained=(diff==1).sum(),lost=(diff==-1).sum(),extra_admit_ok=T[mask&(R[:,0]==0),1].sum(),foregone_ok=R[mask&(T[:,0]==0),1].sum()))
    arr=np.concatenate(vals,axis=1);draw=boots(cal,arr).reshape(10000,len(vals),5)
    for j,row in enumerate(dots):
        t=vals[j].sum(0);B=draw[:,j];B=B[B[:,0]>0]
        row['valid']=len(B)
        ci=np.quantile(B[:,1:]/B[:,:1]*[bid,100,100,100],[.025,.975],axis=0)
        for k,f in enumerate(fields):
            row[f]=t[k+1]/t[0]*(bid if not k else 100)
            row['lo_'+f],row['hi_'+f]=ci[:,k]
        sets[1].append(row)
    return arms
def main():
    results=([],[]);out=[];tim=[]
    for prefix in sys.argv[1:] or ['r5']:
        plan,z=data(prefix)
        groups=([0,20,22] if prefix=='r5' else list(plan.y.unique()))
        for y in groups:
            F=plan if y==0 else plan[plan.y==y]
            for method,m in F.groupby('admit'):
                tim.append(dict(y=y,admit=method,N=len(m),median_ms=1000*m.seconds.median(),p95_ms=1000*m.seconds.quantile(.95),flags=m.flag.sum()))
            D=z if y==0 else z[z.y==y]
            for subset in (['primary','stress'] if y==0 else ['primary']):
                sel=F[F.common] if subset=='stress' else F
                cal=pd.MultiIndex.from_frame(sel[keys].drop_duplicates().sort_values(keys))
                B={}
                for amp in ([.5,1,1.5] if subset=='stress' else [1]):
                    for bid in ([500] if subset=='stress' else [300,500]):
                        u=D[(D.amp==amp)&(D.bid==bid)]
                        if subset=='stress':u=u[u.common&u.policy.isin(['lag','risk','first'])]
                        label=dict(subset=subset,y=y,bid=bid,amp=amp)
                        for tol in [0,1,1000]:
                            a=quantify(results,cal,u,label,tol)
                            if tol==0:B[bid]=a
                if subset!='primary':continue
                for test,ref in [('SH','UM'),('QH','UM'),('SM','UM'),('SH','SR'),('QH','QR')]:
                    if not all(ref in b and test in b for b in B.values()):continue
                    X=np.column_stack([np.ones(len(cal))]+[b*(B[b][test][:,1]-B[b][ref][:,1]) for b in [300,500]])
                    boot=boots(cal,X)
                    lower,upper=np.quantile((boot[:,1]-boot[:,2])/boot[:,0],[.025,.975])
                    out.append(dict(y=y,test=test,ref=ref,difference_low_minus_high=(X[:,1]-X[:,2]).mean(),lo=lower,hi=upper))
    s,v=[pd.DataFrame(r) for r in results]
    s.to_csv(OUT/'r5_summary.csv',index=False)
    v.to_csv(OUT/'r5_pairs.csv',index=False)
    pd.DataFrame(out).to_csv(OUT/'r5_interaction.csv',index=False)
    pd.DataFrame(tim).to_csv(OUT/'r5_timing.csv',index=False)
    print(s.query('subset=="primary" and tol_W==0')[['y','bid','code','accepted','ok','credit','early','later','over','large','invalid','p95','worst','median_ms']].round(2).to_string(index=False))
    print(v.query('subset=="primary" and pool=="all"')[['y','bid','ref','test','gained','lost','foregone_ok','gain_kW','lo_gain_kW','hi_gain_kW','early_pp','later_pp']].round(2).to_string(index=False))
if __name__=='__main__':main()
