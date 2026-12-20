"""Rolling-origin experiments. Nothing observed later than yesterday enters the joint forecast.
Ablations with realized PV or demand and the perfect-information comparator are labelled."""
import os
from ev import *
def source(y):
    x,g=np.split(pd.read_csv(f'input/profiles{y}.csv').values,2,axis=1)
    x=x.reshape(365,24,-1)
    groups=np.stack([x[:,:,j::4].mean(2) for j in range(4)],axis=-1)
    L=.025+.170*groups/groups[:28].max(axis=(0,1))
    a=.25+.32*x.mean(2)/x[:28].mean(2).max()
    pv=.30*(g[:,g[:28*24].max(axis=0)>0].mean(axis=1)/1000).reshape(365,24)
    return a[:,16:],L[:,16:],pv[:,16:]
def lagmean(x,lag):
    z=np.full_like(x,np.nan)
    for k in range(max(lag),len(x)):z[k]=x[k-np.array(lag)].mean(axis=0)
    return z
def check(g,a,p,q):
    v,j,s,l=g.ac(a,p,q)
    k=np.hypot(p,q)/.4/np.minimum(1.,v[...,g.sites])
    good=(v.min(axis=(-2,-1))>=.95-1e-7)&(v.max(axis=(-2,-1))<=1.05+1e-7)&((j/g.limit).max(axis=(-2,-1))<=1.0000001)&(k.max(axis=(-2,-1))<=1.0000001)
    return good,s.real.sum(axis=-1)+l
def setdata(n,y,jpl):
    g=Grid(n);a,L,pv=source(y)
    weekly=[7,14,21,28]
    aa=lagmean(a,weekly);LL=lagmean(L,weekly);pvf=lagmean(pv,list(range(1,8)))
    ev=np.full_like(L,.060);ef=ev.copy()
    ix=np.arange(365)
    if jpl:
        t=pd.read_csv('input/ev_days.csv')
        ids=t[(t.site=='jpl')&(t.ref=='flat')].index
        ev0=np.load('input/ev_aggregate.npz')['reference'][ids]
        ix=np.arange(90)+{20:248,22:36}[y]
        ev[ix]=ev0;ef[ix]=lagmean(ev0,weekly)
    d=L+ev-pv[:,:,None]
    return g,ix,a,L,pv,ev,d,aa,LL,pvf,ef
def task2(job):
    n,y,arm,method,group=job
    g,ix,a,L,pv,ev,d,aa,LL,pvf,ef=setdata(n,y,group=='jpl')
    first=56
    if method in ('pv','oracle'):aa=a;LL=L
    if method in ('load','oracle'):pvf=pv
    if method=='oracle':ef=ev
    dh=LL+ef-pvf[:,:,None]
    valid,head=check(g,a,pw(d),d*0)
    s=ix[28:]
    val=np.zeros(365,bool);hat=np.zeros_like(head)
    val[s],hat[s]=check(g,aa[s],pw(dh[s]),dh[s]*0)
    room=head.max(axis=1,keepdims=True)-head
    rp=hat.max(axis=1,keepdims=True)-hat
    m=Model(g,H=6,ev=0 if group=='jpl' else .06,peak=0)
    C=m.problem.constraints.copy()
    if arm[0]=='3':C+=[m.c[3:]==0]
    if arm[1]=='3':C+=[m.h[3:]==0]
    # In guarded cases use hourly recovery ceilings, leaving the forecast baseline feasible.
    if method.startswith('q'):
        guard=cp.Parameter(6)
        assert C[0].shape==(2,4)
        P=next(x for x in m.problem.variables() if x.id==m.sendP.id)
        C+=[P[2:,g.par==0][:,0]<=guard]
    m.problem=cp.Problem(m.problem.objective,C)
    rows=[];packed=[]
    for i in ix[first:]:
        row=dict(n=n,y=y,arm=arm,method=method,group=group,day=i+1,baseOK=int(valid[i]),planOK=int(val[i]),peak=head[i].max(),peak_forecast=hat[i].max(),loadMAE=np.mean(np.abs((aa[i]-a[i])*g.pq.real.sum()+(LL[i]-L[i]).sum(axis=1))),pvMAE=np.mean(abs(pvf[i]-pv[i]))*4,evMAE=np.mean(abs((ef[i]-ev[i]).sum(axis=1))),roomMAE=np.mean(abs((rp[i]-room[i])[2:])))
        rows.append(row)
        if not val[i]:continue
        if method.startswith('q'):
            hist=(rp[i-28:i,2:]-room[i-28:i,2:])
            margin=np.maximum(0,np.quantile(hist,float(method[1:])/100,axis=0))
            guard.value=hat[i,2:]+np.maximum(0,rp[i,2:]-margin)
        z=m.solve(aa[i],dh[i],hat[i].max())
        dc=m.dc.value-dh[i];q=m.q.value.copy()
        p0=pw(d[i]);p=pw(d[i]+dc)
        ok,H=check(g,a[i],p,q)
        offer=z['F'];delivery=(p0[:2]-p[:2]).sum(axis=1).min()
        uplift=(H.max()-head[i].max())
        safe=.97*(-dc[:2].sum(axis=1)).min()
        row.update(offer=offer,safe=safe,delivery=delivery,headDelivery=(head[i,:2]-H[:2]).min(),newpeak=H.max(),rise=uplift,physical=int(ok),inaccurate=z['inaccurate'],balance=z['balance'],violPlan=max(z['a_line'],z['r_line'],z['a_conv'],z['r_conv']),vmLoPlan=min(z['a_vmin'],z['r_vmin']),vmHiPlan=max(z['a_vmax'],z['r_vmax']),peakErrPlan=(m.replay[5].real.sum(axis=1)+m.replay[6]).max()-hat[i].max())
        if method in ('joint','q90','oracle'):
            packed.append(dict(n=n,y=y,arm=arm,method=method,group=group,day=i+1,a=a[i],base=p0,p=p,q=q,offer=offer,delivery=delivery,load=(L[i].sum(1)+g.pq.real.sum()*a[i]),loadhat=(LL[i].sum(1)+g.pq.real.sum()*aa[i]),pv=pv[i]*4,pvhat=pvf[i]*4,head=head[i],hat=hat[i],real=H))
    return rows,packed
if __name__=='__main__':
    jobs=[(n,y,arm,method,'annual') for n in [33,69] for y in [20,22] for arm in ['33','36','63','66'] for method in (['oracle','joint','q90'] if arm!='66' else ['oracle','joint','load','pv','q75','q90','q95'])]
    import sys
    if '--annual-only' not in sys.argv:
        jobs+=[(n,y,arm,method,'jpl') for n in [33,69] for y in [20,22] for arm in ['33','63'] for method in ['oracle','joint','q90']]
    R=[];C=[]
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS', '2'))) as pool:
        fts={pool.submit(task2,j):j for j in jobs}
        for f in cf.as_completed(fts):
            rows,c=f.result();R+=rows;C+=c;print(fts[f],len(rows),flush=True)
    df=pd.DataFrame(R).sort_values(['group','n','y','arm','method','day'])
    df.to_csv(OUT/'forecast.csv',index=False)
    C.sort(key=lambda x:(x['group'],x['n'],x['y'],x['arm'],x['method'],x['day']))
    np.savez_compressed(OUT/'forecast_controls.npz',**{k:np.stack([r[k] for r in C]) for k in C[0]})
    print(df[['baseOK','planOK','physical','balance','peakErrPlan','violPlan','vmLoPlan','vmHiPlan']].agg(['min','max','mean']))
