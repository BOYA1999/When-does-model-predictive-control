"""R5 causal rolling control and replay. All policies share admissions within each planning method."""
from r5plan import *
from mpc import Restore,plan,project,evaluate,prediction,sp,vec,cone
class Risk:
    """Minimize the largest signed budget overrun over the remaining recovery hours, holding h and q fixed."""
    def __init__(self,g,T):
        m=g.n-1
        self.d=d=cp.Parameter((T,4)); self.a=a=cp.Parameter((T,1))
        self.q=q=cp.Parameter((T,4)); self.energy=energy=cp.Parameter(4)
        self.c=c=cp.Variable((T,4));p=cp.Variable((T,4))
        v=cp.Variable((T,m));j=cp.Variable((T,m));P=cp.Variable((T,m));Q=cp.Variable((T,m))
        r,x=g.z.real,g.z.imag;s=.4*.99995
        M=sp.csc_matrix(g.M);B=sp.csc_matrix(g.B)
        u=v@B.T+(g.par==0).astype(float)[None,:]*g.v0**2
        C=[c>=0,c<=.20,cp.sum(c,axis=0)==energy,p>=(d+c)/.97,p>=.97*(d+c),
           cp.SOC(np.full(T*4,s),cp.vstack([vec(p),vec(q)])),cone(p,q,np.full((T,4),s*s),v[:,g.sites]),
           P@M==a@g.pq.real[None,:]+p@g.H+cp.multiply(r,j),
           Q@M==a@g.pq.imag[None,:]+q@g.H+cp.multiply(x,j),
           v==u-2*(cp.multiply(r,P)+cp.multiply(x,Q))+cp.multiply(abs(g.z)**2,j),
           v>=.95002**2,v<=1.04998**2,j<=(g.limit*.99995)**2,cone(P,Q,j,u)]
        head=P[:,g.par==0][:,0]
        self.cap=cp.Parameter(T)
        self.first=cp.Parameter()
        C+=[cp.sum(c[0])<=self.first]
        self.prob=cp.Problem(cp.Minimize(cp.max(head-self.cap)+1e-4*(cp.sum(head)+cp.sum_squares(c))),C)
    def solve(self,a,d,q,e,cap,first=.8,solver='CLARABEL'):
        self.cap.value=cap;self.first.value=first
        self.a.value=a[:,None];self.d.value=d;self.q.value=q;self.energy.value=e
        try:
            if solver=='ECOS':self.prob.solve(solver=cp.ECOS,max_iters=280,abstol=1.e-8,reltol=1.e-8,feastol=1.e-8)
            else:self.prob.solve(solver=cp.CLARABEL,tol_gap_abs=1e-8,tol_gap_rel=1e-8,tol_feas=1e-8,max_iter=160)
        except cp.SolverError:return None,2
        z=self.c.value
        if z is None or not np.isfinite(z).all() or max(abs(z.sum(0)-e))>1e-6 or z.max()>.200001 or z.min()<-1e-6 or z[0].sum()>first+1e-6:return None,2
        return z.copy(),int(self.prob.status!=cp.OPTIMAL)

def state(D,i,amp,bid):
    r={k:x[i] for k,x in D.items()}
    if amp!=1:
        a,d,head,v=source5(int(r['n']),int(r['y']))[-1][amp]
        j=int(r['day'])-1
        assert v[j] and r['common']
        r.update(a=a[j],d=d[j],head=head[j],base=pw(d[j]))
    r['request']=bid/1000
    scale=r['request']/r['safe']
    assert 0<scale<=1
    for k in ('b','c','f','h','q'):r[k]=r[k]*scale
    return r
def budget(g,r,k):
    t=k+2
    a,d=prediction(r,t,'lag')
    _,y=check(g,a,pw(d),d*0)
    # Only completed baseline readings are released. Actual current and future hours are masked.
    peak=max(r['head'][:t].max(),y.max())
    cap=y+np.maximum(0,peak-y-r['margin'][k,k:])
    return a,d,cap
def execute(g,r,pol,cache,risk,solver='CLARABEL'):
    if pol in ('lag','static','frozen'):
        c,status=plan(r,pol,cache,solver=solver)
        return c,np.r_[status,0],-1.,-1.,np.zeros((5,6))
    c=r['c'].copy();E=r['b'].sum(0)/.9
    stats=np.zeros(6,int);first=-1.;unrestricted=-1.
    budgets=np.zeros((5,6))
    for k in range(5):
        a,d,cap=budget(g,r,k)
        budgets[k,k:]=cap
        args=(a,d+r['h'][k:],r['q'][k+2:],E,cap)
        z,stats[k]=risk[6-k].solve(*args,solver=solver)
        if z is not None:c[k:]=project(z,E)
        if k==0:
            unrestricted=c[0].sum()
            if pol!='risk':
                fraction={'first':.5,'first25':.25,'first75':.75}[pol]
                first=max(unrestricted*fraction,np.maximum(0,E-1.).sum())
                zz,stats[5]=risk[6].solve(*args,first=first,solver=solver)
                if zz is not None:c[:]=project(zz,E)
        E-=c[k]
    return c,stats,first,unrestricted,budgets
def choices(admit,amp,bid,prefix):
    if amp!=1.:
        return ['lag','risk','first']
    modes=['frozen','static','lag','risk','first']
    if prefix=='r5' and bid==500:modes+=['first25','first75']
    return modes
def task(job):
    prefix,n,ids,suffix=job
    D=archive(prefix+'_plans')
    g=Grid(n)
    cache={k:Restore(g,k) for k in range(2,7)}
    risk={k:Risk(g,k) for k in range(2,7)}
    rows=[];saved=[];st=clock()
    for i in ids:
        for bid in (300,500):
            if D['safe'][i]<bid/1000:continue
            amps=[1.,.5,1.5] if bid==500 and D['common'][i] and prefix=='r5' else [1.]
            for amp in amps:
                r=state(D,i,amp,bid)
                modes=choices(r['admit'],amp,bid,prefix)
                for pol in modes:
                    tic=clock()
                    c,stat,first,free,B=execute(g,r,pol,cache,risk)
                    ms=1000*(clock()-tic)
                    e,head=evaluate(g,r,c)
                    gap=head.max()-r['head'].max()
                    assert abs(gap-e['rise'])<1.e-9
                    tag=dict(i=i,bid=bid,amp=amp,policy=pol)
                    desc=dict(n=n,y=r['y'],day=r['day'],admit=r['admit'],common=r['common'])
                    rows.append(dict(**tag,**desc,**e,strict=int(gap<=0 and e['electrical']),
                        rise18=head[2]-e['peak'],rise_after=head[3:].max()-e['peak'],charge18=c[0].sum(),
                        free18=free,cap18=first,flags=(stat==1).sum(),fallback=(stat==2).sum(),ms=ms))
                    saved.append(dict(**tag,c=c,head=head,status=stat,cap=B))
    print(prefix,n,ids[0],len(rows),round(clock()-st,1),flush=True)
    return rows,saved
def main(prefix):
    D=archive(prefix+'_plans')
    count=int(os.getenv('MPC_WORKERS','12'))
    # Keep the archived solver batches even when the process count changes.
    # Reusing a conic model within a batch can affect the last digits.
    batches=9 if prefix=='ext' else 12
    jobs=[]
    for n in [69,33]:
        ix=np.flatnonzero(D['n']==n)
        # Seeded order balances the two feeder workloads across workers.
        ix=np.random.default_rng(4500+n).permutation(ix)
        for group in np.array_split(ix,batches):
            if len(group):jobs.append((prefix,n,group,''))
    R=[];S=[]
    with cf.ProcessPoolExecutor(max_workers=count) as pool:
        for r,s in pool.map(task,jobs):R+=r;S+=s
    z=pd.DataFrame(R)
    z.to_csv(OUT/(prefix+'_outcomes.csv'),index=False)
    np.savez_compressed(OUT/(prefix+'_controls.npz'),**stack(S))
    main=z[z.amp==1].copy();main['above18']=main.rise18>0
    print(main.groupby(['bid','admit','policy']).agg({'i':'size','strict':'sum','above18':'sum','electrical':'sum','flags':'sum','fallback':'sum','ms':'median'}).round(2).to_string())
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'r5')
