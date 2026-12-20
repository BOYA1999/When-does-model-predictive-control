"""Additional daily PV sweep. The 0 and 300 kW endpoints are from experiment.py."""
import os
from experiment import *
def batch(job):
    n,y,size,policy=job
    a,d=get(y,pv=size/1000);g=Grid(n)
    def check(A,D):
        p=pw(D);v,j,s,L=g.ac(A,p,0*p)
        ok=(v.min(axis=(1,2))>=.95)&(v.max(axis=(1,2))<=1.05)&((j/g.limit).max(axis=(1,2))<=1)&((abs(p)/np.minimum(1.,v[:,:,g.sites])).max(axis=(1,2))<=.4)
        return (s.real.sum(axis=2)+L).max(axis=1),ok
    m=Model(g,peak=0)
    base,ok=check(a,d)
    if policy=='fixed':base,_=check(*get(y,pv=0))
    R=[]
    for i in np.flatnonzero(ok):
        row=m.solve(a[i,:5],d[i,:5],base[i])
        _,p,q,v,j,s,L=m.replay
        row.update(n=n,y=y,day=i+1,pv=size,policy=policy,peak0=base[i],peak_delta=(s.real.sum(axis=1)+L).max()-base[i])
        R.append(row)
    return pd.DataFrame(R)
if __name__=='__main__':
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS', '2'))) as pool:
        frames=list(pool.map(batch,[(n,y,size,k) for n in [33,69] for y in [20,22] for size in [100,200,400,500] for k in ['fixed','own']]))
    extra=pd.concat(frames)
    assert extra.peak_delta.max()<2e-6 and extra.balance.max()<1e-8
    assert extra[['a_line','a_conv','r_line','r_conv']].max().max()<1.000001
    assert extra[['a_vmax','r_vmax']].max().max()<1.050001 and extra[['a_vmin','r_vmin']].min().min()>.949999
    extra.to_csv(OUT/'solar_additional.csv',index=False)
    df=pd.read_csv(OUT/'daily.csv')
    for arm,size,k in [('nPV0',0,'own'),('nPV0',0,'fixed'),('neutral',300,'own'),('matched',300,'fixed')]:
        frames.append(df[df.arm.eq(arm)&df.F.notna()].assign(pv=size,policy=k))
    u=pd.concat(frames).pivot(index=['n','y','day'],columns=['policy','pv'],values='F').dropna()
    print(len(extra),extra.inaccurate.sum(),(extra.backoff<1).sum())
    print(u.groupby(level=[0,1]).mean().round(5).to_string())
    out=[]
    for (n,y),x in u.groupby(level=[0,1]):
        for k in ['fixed','own']:
            for size in range(0,501,100):
                s=x[k,size];dd=s-x[k,0]
                out.append([n,y,k,size,len(s),s.mean(),s.median(),dd.mean(),(dd>.001).sum(),(dd<-.001).sum()])
    pd.DataFrame(out,columns='n y policy pv count mean median delta up down'.split()).to_csv(OUT/'solar_summary.csv',index=False)
