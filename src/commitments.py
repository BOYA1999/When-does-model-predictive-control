"""Recover B6E6 device trajectories for the paired fixed-service experiments.

The R2 archive stores the realized power but does not split DC actions among
resources. Re-solve only the unique accepted planning problems from their
original inputs. All values for acceptance, actual performance and device
controls are checked against R2 before writing results/commit.npz.
"""
from forecast import Model, setdata, check, cp, pw, OUT, np, pd, cf
import os
KEY = ['n','y','day','method','request']
def plan(job):
    n,y,method,days=job
    g,ix,a,L,pv,ev,d,aa,LL,pvf,ef=setdata(n,y,False)
    dh=LL+ef-pvf[:,:,None]
    valid,head=check(g,a,pw(d),d*0)
    s=ix[28:]
    val=np.zeros(365,bool);hat=np.zeros_like(head)
    val[s],hat[s]=check(g,aa[s],pw(dh[s]),dh[s]*0)
    room=head.max(axis=1,keepdims=True)-head
    rp=hat.max(axis=1,keepdims=True)-hat
    m=Model(g,H=6,ev=.06,peak=0)
    C=m.problem.constraints.copy()
    if method=='q90':
        guard=cp.Parameter(6)
        P=next(x for x in m.problem.variables() if x.id==m.sendP.id)
        C+=[P[2:,g.par==0][:,0]<=guard]
    m.problem=cp.Problem(m.problem.objective,C)
    rows=[]
    # Preserve Clarabel's initial data scaling from the original day-57 setup.
    for day,requests in sorted(({57:[]} | days).items()):
        i=int(day)-1
        assert i>=56 and valid[i] and val[i]
        if method=='q90':
            hist=(rp[i-28:i,2:]-room[i-28:i,2:])
            margin=np.maximum(0,np.quantile(hist,0.9,axis=0))
            guard.value=hat[i,2:]+np.maximum(0,rp[i,2:]-margin)
        m.solve(aa[i],dh[i],hat[i].max())
        b,f,c,h,q=[x.value.copy() for x in (m.b,m.f,m.c,m.h,m.q)]
        safe=.97*(b+f).sum(1).min()
        assert np.max(abs(m.dc.value-dh[i]-np.vstack([-b-f,c+h])))<1.e-10
        for req in requests:
            factor=req/safe
            assert 0 < factor <= 1.
            rows.append(dict(n=int(n),y=int(y),day=int(day),method=method,request=req,
                            a=a[i],a_hat=aa[i],d=d[i],d_hat=dh[i],safe=safe,
                            b=b*factor,f=f*factor,c=c*factor,h=h*factor,q=q*factor,
                            base=pw(d[i]),head=head[i]))
    return rows

def verify(z,T):
    idx=pd.MultiIndex.from_frame(pd.DataFrame({k:z[k] for k in KEY}))
    assert idx.is_unique and idx.equals(pd.MultiIndex.from_frame(T[KEY]))
    assert all(np.isfinite(v).all() for k,v in z.items() if k!='method')
    b,f,c,h,q=[z[k] for k in ('b','f','c','h','q')]
    for x,u in [(b,.2),(f,.06),(c,.2),(h,.14)]:assert x.min()>=0 and x.max()<=u+1.e-10
    assert abs(q[:,:2]).max()<1.e-9 and abs(q).max()<=.16000001
    assert abs(b.sum(1)-.9*c.sum(1)).max()<1.e-9
    assert abs(f.sum(1)-h.sum(1)).max()<1.e-9
    assert abs(.97*(b+f).sum(2).min(1)-z['request']).max()<1.e-10
    p=pw(z['d']+np.concatenate([-b-f,c+h],axis=1))
    # Also compare each hourly net MW and MVAr to archived trajectories.
    with np.load(OUT/('forecast_controls.npz' if (OUT/'forecast_controls.npz').exists() else 'forecast_B6E6.npz')) as old:
        chosen=(old['group']=='annual')&(old['arm']=='66')&(old['method']!='oracle')
        keys=KEY[:-1]
        index=pd.MultiIndex.from_frame(pd.DataFrame({k:old[k][chosen] for k in keys}))
        ii=index.get_indexer(pd.MultiIndex.from_frame(T[keys]))
        assert min(ii)>=0
        def align(k):return old[k][chosen][ii]
        np.testing.assert_allclose(align('head'),z['head'],atol=1.e-10,rtol=0)
        np.testing.assert_allclose(align('base'),z['base'],atol=1.e-10,rtol=0)
        p_old=align('p')
        dc_old=np.minimum(.97*p_old,p_old/.97)-z['d']
        frac=T.fraction.to_numpy()[:,None,None]
        errP=np.max(abs(p-pw(z['d']+dc_old*frac)))
        errQ=np.max(abs(q-align('q')*frac))
        print('Max P / Q change vs scaled R2, MW / MVAr:',errP,errQ)
        err_bound=max(errP,errQ)
    actual=np.empty(len(T));valid=np.zeros(len(T),bool)
    for n in [33,69]:
        mask=z['n']==n
        from grid import Grid
        valid[mask],head=check(Grid(n),z['a'][mask],p[mask],q[mask])
        actual[mask]=head.max(1)-z['head'][mask].max(1)
    delivery=(z['base'][:,:2]-p[:,:2]).sum(2).min(1)
    success=(actual<=.001)&valid&(delivery>=z['request']-1.e-8)
    for name,data in [('safe',z['safe']),('fraction',z['request']/z['safe']),('rise',actual),('delivered',delivery)]:
        err=np.max(abs(data-T[name].values))
        print('Max absolute difference for',name,err)
        err_bound=max(err_bound,err)
    for name,data in [('success',success),('over',actual>.001),('invalid',~valid)]:
        assert np.array_equal(T[name].values,data)
    assert err_bound<1.e-6, err_bound
    print(T.groupby(['method','request'])[['dispatch','success','over','invalid']].sum())
    print('Accepted scaled dispatches:',len(T),'all identities, controls and classifications checked.')

def main():
    raw=pd.read_csv(OUT/'target.csv')
    T=raw[(raw.policy=='scaled')&(raw.dispatch==1)].copy().sort_values(KEY).reset_index(drop=True)
    assert set(T.groupby(['method','request']).groups)=={(m,r) for m in ('joint','q90') for r in (.3,.5)}
    jobs=[(int(n),int(y),method,t.groupby('day').request.agg(list).to_dict())
          for (n,y,method),t in T.groupby(['n','y','method'])]
    print('Re-solving',sum(len(task[3]) for task in jobs),'unique plans',flush=True)
    R=[]
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS','8'))) as pool:
        for r in pool.map(plan,jobs):
            R+=r
            print('assembled',len(R),flush=True)
    R.sort(key=lambda r:tuple(r[k] for k in KEY))
    z={k:np.stack([r[k] for r in R]) for k in R[0]}
    verify(z,T)
    np.savez_compressed(OUT/'commit.npz',**z)
if __name__=='__main__':main()
