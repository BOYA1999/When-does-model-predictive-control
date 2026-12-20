"""Post hoc restart experiment. Fix the first k decisions, reveal the remaining inputs.
First implementable action of the original MPC never has this information.
"""
from bids import np,pd,OUT,read,Grid,scale,evaluate,Restore,cf,os,K
from mpc import project
def from_bid():
    D=read()
    z=pd.read_csv(OUT/'bid_outcomes.csv')
    ix=(z.bid==500)&(z.policy!='oracle')
    z=z.loc[ix].copy()
    with np.load(OUT/'bid_controls.npz') as f:C={k:f[k][ix] for k in ['c','head','i','policy']}
    assert np.array_equal(C['i'],z.i) and np.array_equal(C['policy'],z.policy)
    return D,z.reset_index(drop=True),C
def run(job):
    n,ids=job
    D,z,C=from_bid()
    g=Grid(n);cache={h:Restore(g,h) for h in [2,3,4,5]}
    ar=[];rec=[]
    for i in ids:
        r=scale({k:x[i] for k,x in D.items()},500)
        sub=z[z.i==i].set_index('policy',drop=False)
        refs=z[z.i==i].reset_index().set_index('policy')['index']
        for policy in ['lag','frozen']:
            original=C['c'][refs[policy]]
            for k in range(6):
                c=original.copy();flag=0
                if k==0:c=C['c'][refs['perfect']].copy()
                elif k<5:
                    E=r['b'].sum(0)/.90-c[:k].sum(0)
                    new,flag=cache[6-k].solve(r['a'][2+k:],r['d'][2+k:]+r['h'][k:],r['q'][2+k:],E)
                    if new is not None:c[k:]=project(new,E)
                ev,head=evaluate(g,r,c)
                assert np.max(abs(head[:2+k]-C['head'][refs[policy],:2+k]))<1e-9
                gap=head-r['head'].max()
                rec.append(dict(i=i,n=n,y=r['y'],day=r['day'],policy=policy,k=k,start=18+k,flag=flag,
                                past_rise=gap[:2+k].max(),future_rise=gap[2+k:].max(),**ev))
                ar.append(dict(i=i,policy=policy,k=k,c=c,head=head))
    return rec,ar
def main():
    workers=int(os.getenv('MPC_WORKERS','10'))
    D,z,C=from_bid()
    jobs=[(n,idx) for n in [69,33] for idx in np.array_split(z[(z.n==n)&(z.policy=='lag')].i.to_numpy(),workers)]
    R=[];A=[]
    with cf.ProcessPoolExecutor(max_workers=workers) as pool:
        for r,c in pool.map(run,jobs):R+=r;A+=c
    pd.DataFrame(R).to_csv(OUT/'switch.csv',index=False)
    np.savez_compressed(OUT/'switch_controls.npz',**{k:np.stack([r[k] for r in A]) for k in A[0]})
def check():
    D,z,C=from_bid()
    raw=pd.read_csv(OUT/'switch.csv')
    assert len(raw)==635*2*6
    with np.load(OUT/'switch_controls.npz') as f:A=dict(f)
    for k in ['i','policy','k']:assert np.array_equal(A[k],raw[k])
    assert np.all(np.abs(A['head'].max(1)-raw.peak-raw.rise)<1e-9)
    # Independently check actual terminal obligations, archived actions and power via nodal admittance.
    from verify_mpc import Nodal,terminal
    assert A['c'].min()>=-1e-7 and A['c'].max()<=.2000001
    ix=raw.i.to_numpy()
    s=.5/D['safe'][ix,None,None]
    b,f,h,q=[D[k][ix]*s for k in ('b','f','h','q')]
    assert abs(.9*A['c'].sum(1)-b.sum(1)).max()<1e-7
    p=terminal(D['d'][ix]+np.concatenate([-b-f,h+A['c']],axis=1))
    err=0
    for n in [33,69]:
        G=Nodal(n);all_ix=np.flatnonzero(raw.n==n)
        for l in range(0,len(all_ix),125):
            j=all_ix[l:l+125]
            _,v,li,H,res=G.solve(D['a'][ix[j]].ravel(),p[j].reshape(-1,4),q[j].reshape(-1,4))
            err=max(err,res,abs(H.reshape(-1,8)-A['head'][j]).max())
            conv=(np.hypot(p[j],q[j])/.4/np.minimum(1.,v[:,G.site-1].reshape(-1,8,4))).max((1,2))
            ok=(v.reshape(len(j),-1).min(1)>=.95-1e-7)&(v.reshape(len(j),-1).max(1)<=1.05+1e-7)&(li.reshape(len(j),-1).max(1)<=1.0000001)&(conv<=1.0000001)
            assert np.array_equal(ok,raw.electrical.to_numpy()[j])
    assert err<1e-8
    print('Nodal error',err,'solver flags',raw.flag.value_counts().to_dict())
    print('electrically invalid',len(raw[raw.electrical==0]))
    stats=[]
    for tol in [0,1,1000]:
        for pol in ['lag','frozen']:
            v=raw[raw.policy==pol].copy()
            v['ok']=((v.rise<=tol*1e-6)&(v.electrical==1)).astype(int)
            m=v.pivot(index='i',columns='k',values='ok')
            for k,p0 in [(0,'perfect'),(5,pol)]:
                ref=z[z.policy==p0].set_index('i').loc[m.index]
                assert (m[k]==((ref.rise<=tol*1e-6)&(ref.electrical==1))).all()
            back=(m.diff(axis=1)>0).sum().sum()
            print(tol,pol,'non-monotone transitions',back,'successes',m.sum().tolist())
            for k in range(6):
                now=v[v.k==k].set_index('i').loc[m.index]
                fail=(m[0]==1)&(m[k]==0)
                already=(now.past_rise>tol*1e-6)
                stats.append(dict(tol_W=tol,policy=pol,k=k,start=k+18,total=len(m),success=m[k].sum(),fail_after_initial_pass=fail.sum(),already_over=(fail&already).sum(),no_pass_before_breach=(fail&~already).sum(),later_switch_gains=(m[k]>m[k-1]).sum() if k else 0))
    s=pd.DataFrame(stats)
    s.to_csv(OUT/'switch_summary.csv',index=False)
    print(s[s.tol_W==0].to_string(index=False))
if __name__=='__main__':
    import sys
    if '--check' not in sys.argv:main()
    check()
