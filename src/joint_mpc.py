"""Sensitivity with both obligations adjustable during return, fixed connected fleet only."""
from mpc import *
class Both:
    def __init__(self,g,T):
        self.h=h=cp.Variable((T,4));self.hh=hh=cp.Parameter(4)
        self.d=d=cp.Parameter((T,4))
        # This is an explicit copy of the physical cones to retain simple CVXPY parameter updates.
        self.a=a=cp.Parameter((T,1));self.q=q=cp.Parameter((T,4));self.e=e=cp.Parameter(4)
        self.c=c=cp.Variable((T,4));p=cp.Variable((T,4));m=g.n-1
        v=cp.Variable((T,m));j=cp.Variable((T,m));P=cp.Variable((T,m));Q=cp.Variable((T,m))
        r,x=g.z.real,g.z.imag;s=.4*.99995
        M=sp.csc_matrix(g.M);B=sp.csc_matrix(g.B)
        u=v@B.T+(g.par==0).astype(float)[None,:]*g.v0**2
        C=[c>=0,c<=.20,cp.sum(c,axis=0)==e,h>=0,h<=.14,cp.sum(h,axis=0)==hh,p>=(d+c+h)/.97,p>=.97*(d+c+h),
           cp.SOC(np.full(T*4,s),cp.vstack([vec(p),vec(q)])),cone(p,q,np.full((T,4),s*s),v[:,g.sites]),
           P@M==a@g.pq.real[None,:]+p@g.H+cp.multiply(r,j),
           Q@M==a@g.pq.imag[None,:]+q@g.H+cp.multiply(x,j),
           v==u-2*(cp.multiply(r,P)+cp.multiply(x,Q))+cp.multiply(abs(g.z)**2,j),
           v>=.95002**2,v<=1.04998**2,j<=(g.limit*.99995)**2,cone(P,Q,j,u)]
        head=P[:,g.par==0][:,0]
        self.prob=cp.Problem(cp.Minimize(cp.max(head)+1e-4*(cp.sum(head)+cp.sum_squares(c)+cp.sum_squares(h))),C)
    def solve(self,a,d,q,e,hh):
        self.a.value=a[:,None];self.d.value=d;self.q.value=q;self.e.value=e;self.hh.value=hh
        try:self.prob.solve(solver=cp.CLARABEL,tol_gap_abs=1e-8,tol_gap_rel=1e-8,tol_feas=1e-8,max_iter=160)
        except cp.SolverError:return None,None,2
        c,h=self.c.value,self.h.value
        if c is None or h is None:return None,None,2
        for z,cap,energy in [(c,.2,e),(h,.14,hh)]:
            if not np.isfinite(z).all() or max(abs(z.sum(0)-energy))>1e-6 or z.max()>cap+1e-6 or z.min()<-1e-6:return None,None,2
        return c.copy(),h.copy(),int(self.prob.status!=cp.OPTIMAL)
def planboth(r,mode,cache):
    E=r['b'].sum(0)/.9;V=r['f'].sum(0)
    c=r['c'].copy();h=r['h'].copy();status=np.zeros(5,int)
    for k in range(5 if mode in ('lag','now') else 1):
        a,d=prediction(r,2+k,mode)
        u,w,flag=cache[6-k].solve(a,d,r['q'][k+2:],E,V)
        status[k]=flag
        if u is not None:
            c[k:]=project(u,E)
            h[k:]=project(w/.7,V/.7)*.7
        E=E-c[k];V=V-h[k]
    return c,h,status
def work(job):
    n,ids=job;D=load();g=Grid(n);cache={t:Both(g,t) for t in range(2,7)};R=[];C=[]
    for i in ids:
        r={k:x[i] for k,x in D.items()}
        for mode in ['static','lag','now','perfect']:
            c,h,status=planboth(r,mode,cache)
            assert h.min()>=-1e-8 and h.max()<=.1400001
            desc,head=evaluate(g,{**r,'h':h},c)
            R.append(dict(i=i,**{k:r[k] for k in ['n','y','day','request','method']},policy=mode,**desc,ev_moved=.5*abs(h-r['h']).sum(),flags=(status==1).sum(),fallback=(status==2).sum()))
            C.append(dict(i=i,policy=mode,c=c,h=h,status=status,head=head))
    print(n,len(ids),flush=True)
    return R,C
if __name__=='__main__':
    D=load();workers=int(os.environ.get('MPC_WORKERS','12'))
    jobs=[(n,p) for n in [33,69] for p in np.array_split(np.flatnonzero((D['n']==n)&(D['method']=='joint')),workers)]
    R=[];C=[]
    with cf.ProcessPoolExecutor(max_workers=workers) as pool:
        for r,c in pool.map(work,jobs):R+=r;C+=c
    df=pd.DataFrame(R)
    df.to_csv(OUT/'both_mpc.csv',index=False)
    np.savez_compressed(OUT/'both_mpc_controls.npz',**{k:np.stack([r[k] for r in C]) for k in C[0]})
    print(df.groupby(['request','policy'])[['success','over','electrical','flags','fallback']].sum())
