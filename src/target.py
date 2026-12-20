"""Fixed request dispatch. The scaling factor is computable from the planned DC adjustment alone."""
from forecast import *
def inv(p):return np.minimum(.97*p,p/.97)
def run():
    d=pd.read_csv(OUT/'forecast.csv',dtype={'arm':str})
    d=d[d.group=='annual'].copy()
    k=['n','y','day']
    ok=d.groupby(k)[['baseOK','planOK']].min().min(axis=1)
    with np.load(OUT/'forecast_controls.npz') as z:D={u:z[u] for u in z.files}
    v=pd.DataFrame({u:x for u,x in D.items() if x.ndim==1})
    v=v[(v.group=='annual')&(v.arm=='66')&(v.method!='oracle')].copy()
    v=v[ok.reindex(pd.MultiIndex.from_frame(v[k])).values==1]
    rows=[]
    for (n,method),t in v.groupby(['n','method']):
        a,p,q,base,head=[D[u][t.index] for u in ['a','p','q','base','head']]
        dc=inv(p)-inv(base)
        safe=.97*(-dc[:,:2].sum(2)).min(1)
        meta=d[(d.arm=='66')&(d.method==method)].set_index(k).reindex(pd.MultiIndex.from_frame(t[k]))
        assert abs(meta.safe.to_numpy()-safe).max()<1e-8
        for target in [.3,.5]:
            call=(safe>=target)
            for policy in ['full','scaled']:
                factor=call.astype(float) if policy=='full' else call*target/np.maximum(1e-12,safe)
                delta=factor[:,None,None]
                u=pw(inv(base)+dc*delta)
                valid,imp=check(Grid(n),a,u,q*delta)
                relief=(base[:,:2]-u[:,:2]).sum(2).min(1)
                peak=imp.max(1)-head.max(1)
                success=call&(relief>=target-1.e-8)&valid&(peak<=.001)
                assert np.all(relief[call]>=target-1.e-8)
                r=t[k+['method']].copy()
                for key,x in dict(request=target,policy=policy,safe=safe,dispatch=call.astype(int),fraction=factor,delivered=relief,rise=peak,over=(peak>.001).astype(int),invalid=(~valid).astype(int),success=success.astype(int)).items():r[key]=x
                rows.append(r)
    df=pd.concat(rows,ignore_index=True)
    df.to_csv(OUT/'target.csv',index=False)
    print(df.groupby(['method','request','policy'])[['dispatch','over','invalid','success']].sum())
    print(df[df.request==.5].groupby(['y','method','policy'])[['dispatch','over','invalid','success']].sum())
if __name__=='__main__':run()
