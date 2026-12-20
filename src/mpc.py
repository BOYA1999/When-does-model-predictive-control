"""Annual fixed commitments. Causal hourly feedback with a shrinking horizon.
Power in MW, energy sums in MWh, one hour per step. Positive is import.
"""
from model import *
from pathlib import Path
import time,sys,os,concurrent.futures as cf
OUT=Path('results')
class Restore:
    """Minimize max forecast feeder import over the remaining recovery hours, holding h and q fixed."""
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
        self.prob=cp.Problem(cp.Minimize(cp.max(head)+1e-4*(cp.sum(head)+cp.sum_squares(c))),C)
    def solve(self,a,d,q,e,solver='CLARABEL'):
        self.a.value=a[:,None];self.d.value=d;self.q.value=q;self.energy.value=e
        try:
            if solver=='ECOS':self.prob.solve(solver=cp.ECOS,max_iters=280,abstol=1.e-8,reltol=1.e-8,feastol=1.e-8)
            else:self.prob.solve(solver=cp.CLARABEL,tol_gap_abs=1e-8,tol_gap_rel=1e-8,tol_feas=1e-8,max_iter=160)
        except cp.SolverError:return None,2
        z=self.c.value
        if z is None or not np.isfinite(z).all() or max(abs(z.sum(0)-e))>1e-6 or z.max()>.200001 or z.min()<-1e-6:return None,2
        return z.copy(),int(self.prob.status!=cp.OPTIMAL)
def prediction(r,t,mode,decay=.7):
    # Returns only the as-yet unexecuted recovery window, never a cap from actual future power.
    a=r['a_hat'][t:].copy();d=r['d_hat'][t:].copy()
    if mode=='static':return a,d
    if mode=='perfect':return r['a'][t:].copy(),r['d'][t:].copy()
    j=t if mode=='now' else t-1
    gain=decay**(np.arange(t,8)-j)
    a+=gain*(r['a'][j]-r['a_hat'][j])
    d+=gain[:,None]*(r['d'][j]-r['d_hat'][j])
    return np.maximum(0.,a),d
def project(x,e):
    # roundoff correction at each step leaves the remaining charge attainable at nameplate
    z=[]
    for j,c in enumerate(x):
        u=np.clip(c,np.maximum(0,e-.2*(len(x)-j-1)),np.minimum(.2,e))
        z.append(u);e=e-u
    return np.stack(z)
def plan(r,mode,cache,decay=.7,solver='CLARABEL'):
    E=r['b'].sum(0)/.90
    if mode=='frozen':return r['c'].copy(),np.zeros(5,int)
    if mode=='even':return np.tile(E/6,(6,1)),np.zeros(5,int)
    assert mode in ('lag','now','perfect','static','refresh')
    sched=r['c'].copy();status=np.zeros(5,int)
    for k in range(5 if mode in ('lag','now') else 1):
        a,d=prediction(r,2+k,mode,decay)
        z,flag=cache[6-k].solve(a,d+r['h'][k:],r['q'][k+2:],E,solver)
        status[k]=flag
        # Keep the most recent feasible energy plan on a failed solve.
        if z is not None:sched[k:]=project(z,E)
        E=E-sched[k]
    return sched,status
def evaluate(g,r,c):
    a=r['a'];d=r['d'];q=r['q']
    p=pw(d+np.concatenate([-r['b']-r['f'],r['h']+c]))
    v,j,s,loss=g.ac(a,p,q);head=s.real.sum(1)+loss
    base=r['head'].max()
    rise=head.max()-base
    delivery=(r['base'][:2]-p[:2]).sum(1).min()
    conv=(np.hypot(p,q)/.4/np.minimum(1.,v[:,g.sites])).max()
    line=(j/g.limit).max();vmin=v.min();vmax=v.max()
    electrical=(vmin>=.95-1e-7 and vmax<=1.05+1e-7 and line<=1.0000001 and conv<=1.0000001)
    terminal=np.abs(r['b'].sum(0)-.9*c.sum(0)).max()
    ev=np.abs(r['f'].sum(0)-r['h'].sum(0)).max()
    assert max(ev,terminal)<1.e-7 and c.min()>=-1.e-7 and c.max()<=.2000001
    delivered=delivery>=r['request']-1e-8
    assert delivered
    out=dict(peak=base,real_peak=head.max(),peak_hour=16+head.argmax(),rise=rise,delivery=delivery,
             terminal=terminal,ev_error=ev,vmin=vmin,vmax=vmax,conv=conv,line=line,
             electrical=int(electrical),over=int(rise>.001),success=int(electrical and delivered and rise<=.001),
             reallocated=.5*abs(c-r['c']).sum(),debt=c.sum(),deferral=r['h'].sum())
    return out,head
def load():
    with np.load(OUT/'commit.npz') as z:return {k:z[k] for k in z.files}
def task(job):
    n,ids,modes,sol=job;D=load()
    grid=Grid(n);cache={t:Restore(grid,t) for t in range(2,7)}
    rows=[];ctr=[];tic=time.time()
    for i in ids:
        r={k:x[i] for k,x in D.items()}
        for mode,decay in modes:
            c,stat=plan(r,mode,cache,decay,sol)
            desc,head=evaluate(grid,r,c)
            tag=mode if decay==.7 else mode+str(int(decay*100))
            rows.append(dict(i=i,**{k:r[k] for k in ['n','y','day','request','method']},policy=tag,**desc,flags=(stat==1).sum(),fallback=(stat==2).sum()))
            ctr.append(dict(i=i,policy=tag,c=c,head=head,status=stat))
    print(int(n),len(ids),ids[0],round(time.time()-tic,2),flush=True)
    return rows,ctr
def main():
    D=load()
    mode=sys.argv[1] if len(sys.argv)>1 else 'full'
    workers=int(os.environ.get('MPC_WORKERS','12'))
    jobs=[]
    policies=[(m,.7) for m in ['frozen','even','static','refresh','lag','now','perfect']]
    prefix='mpc'
    if mode=='sensitivity':
        policies=[('lag',v) for v in [.3,1.]];prefix='sensitivity'
    if mode=='test':prefix='pilot'
    if mode=='cross':prefix='cross_mpc';policies=[(m,.7) for m in ['lag','static','now','perfect']]
    for n in [33,69]:
        ok=D['n']==n
        if mode in ('sensitivity','cross','test'):ok&=(D['request']==.5)&(D['method']=='joint')
        ids=np.flatnonzero(ok)
        if mode=='test':ids=ids[::40]
        if mode=='cross':ids=ids[::8]
        for part in np.array_split(ids,min(workers,len(ids))):jobs.append((n,part,policies,'ECOS' if mode=='cross' else 'CLARABEL'))
    R=[];C=[]
    with cf.ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(task,j) for j in jobs]
        for f in cf.as_completed(futures):
            rr,cc=f.result();R+=rr;C+=cc
    df=pd.DataFrame(R).sort_values(['i','policy'])
    C.sort(key=lambda x:(x['i'],x['policy']))
    df.to_csv(OUT/(prefix+'.csv'),index=False)
    np.savez_compressed(OUT/(prefix+'_controls.npz'),**{k:np.stack([r[k] for r in C]) for k in C[0]})
    print(df.groupby(['method','request','policy'])[['success','over','electrical','flags','fallback']].sum().to_string())
if __name__=='__main__':main()
