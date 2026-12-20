"""JPL last 34 days: paired conditional-session and battery-only decisions on the phase model."""
import os
from phase_local import Local,assess,OUT,cp,cf,pw,S,U,np,pd
from forecast import source,lagmean
def prepare13(y,info):
    days=pd.read_csv('input/ev_days.csv')
    idx=days[(days.site=='jpl')&(days.ref=='flat')].index.to_numpy()
    with np.load('input/ev_aggregate.npz') as x:
        ev=x['reference'][idx];cap=x['capacity'][idx]
    ix=np.arange(90)+{20:248,22:36}[y]
    a,L,pv=source(y)
    lag=[7,14,21,28]
    af=lagmean(a,lag)[ix];Lf=lagmean(L,lag)[ix];gf=lagmean(pv,range(1,8))[ix]
    a=a[ix];d=L[ix]+ev-pv[ix,:,None]
    if info=='known':ef=ev
    else:ef=lagmean(ev,lag);cap=cap*0
    dh=Lf+ef-gf[:,:,None]
    z=assess(a,pw(d));zh=z.copy()
    zh[28:]=assess(af[28:],pw(dh[28:]))
    def room(x):return x[:,:,0].max(axis=1,keepdims=True)-x[:,2:,0]
    return idx,cap,a,d,af,dh,z,zh,room(z),room(zh)
def test(job):
    y,info,arm=job
    idx,cap,a,d,af,dh,z,zh,H,Hh=prepare13(y,info)
    rows=[];ctrl=[];m=Local(arm)
    ids=np.arange(56,90)
    for method in (['joint','q90'] if info=='past' else ['oracle','joint','q90']):
        if method=='oracle':A,D,Z,B=a,d,z,H.copy()
        else:A,D,Z,B=af,dh,zh,Hh.copy()
        if method=='q90':
            for i in ids:B[i]=np.maximum(0,Hh[i]-np.maximum(0,np.quantile(Hh[i-28:i]-H[i-28:i],.90,axis=0)))
        r=ids
        b,c,f,h,p=[np.zeros((90,T,4)) for T in [2,6,2,6,8]]
        base=pw(D)
        for k in range(25):
            for i in r:
                b[i],c[i],f[i],h[i],p[i]=m.solve(D[i],base[i],cap[i],B[i])
            plan=assess(A[ids],p[ids])
            exc=plan[:,2:,0]-Z[ids,:,0].max(axis=1,keepdims=True)
            r=ids[exc.max(1)>1.e-7]
            if not len(r):break
            B[ids]=np.maximum(0,B[ids]-np.where(exc>1.e-7,1.15*exc+1e-5,0))
        assert not len(r), (job,method,r,exc.max(),B[r])
        def ok(v):return int(v[:,1].min()>=.95-1e-7 and (v[:,2:6].max(axis=0)<=[1.0500001,2.,600.,1.0000001]).all())
        dc=np.concatenate([-b-f,c+h],axis=1)
        p0=pw(d);actual=pw(d+dc)
        calc=assess(a[ids],actual[ids])
        for l,i in enumerate(ids):
            assert ok(z[i]) and ok(Z[i]) and ok(plan[l])
            X=calc[l]
            peak=z[i,:,0].max()
            offer=(base[i,:2]-p[i,:2]).sum(1).min()
            delivery=(p0[i,:2]-actual[i,:2]).sum(1).min()
            rise=X[:,0].max()-peak
            rows.append(dict(y=y,info=info,idx=idx[i],arm=arm,method=method,offer=offer,delivery=delivery,
                physical=ok(X),peak=peak,rise=rise,fail=int(rise>.001),pass500=int(min(delivery,offer)>=.5 and ok(X) and rise<=.001),
                vmin=X[:,1].min(),vmax=X[:,2].max(),vuf=X[:,3].max(),headA=X[:,4].max(),util=X[:,5].max(),err=X[:,6].max(),
                shift=f[i].sum(),cut_err=(U@h[i]-(1-S)@f[i]-cap[i]).max(),balance=max(abs(b[i].sum(0)-.9*c[i].sum(0)).max(),abs(f[i].sum(0)-h[i].sum(0)).max())))
            ctrl.append(dict(n=13,info=info,method=method,y=y,arm=arm,idx=idx[i],a=a[i],base=p0[i],p=actual[i],q=actual[i]*0,f=f[i],h=h[i],b=b[i],c=c[i],original=z[i],replayed=X))
    return rows,ctrl
if __name__=='__main__':
    R=[];C=[]
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS', '2'))) as ex:
        for rows,cont in ex.map(test,[(y,info,arm) for y in [20,22] for info in ['known','past'] for arm in (['33','36','63','66'] if info=='known' else ['33','63'])]):
            R.extend(rows);C.extend(cont)
    df=pd.DataFrame(R)
    df.to_csv(OUT/'joint13.csv',index=False)
    np.savez_compressed(OUT/'joint13_controls.npz',**{k:np.stack([r[k] for r in C]) for k in C[0]})
    print(df.select_dtypes('number').agg(['min','max']).T)
    print(df.groupby(['info','arm','method']).agg({'offer':'mean','delivery':'mean','fail':'sum','pass500':'sum','physical':'sum','shift':'mean'}).to_string())
