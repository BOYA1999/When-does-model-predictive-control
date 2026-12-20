"""Rotated branch-flow cones, separate converter circle & current limit, timed energy neutrality."""
from grid import *
import cvxpy as cp
import warnings
warnings.filterwarnings('ignore',message='The problem includes')
warnings.filterwarnings('ignore',message='Solution may be inaccurate')
def vec(X):return cp.vec(X,order='C')
def cone(P,Q,w,u):
    # P^2+Q^2 <= w u. w and u scale current squared and voltage squared
    return cp.SOC(vec(w+u),cp.vstack([2*vec(P),2*vec(Q),vec(w-u)]))
class Model:
    def __init__(self,g,A=2,H=3,S=.4,mode='R',soc=.70,ev=.06,batt=.20,eta=.97,eff=.90,local=False,imax=True,peak=None,raw=False):
        self.ev=ev; self.batt=batt; self.soc=soc; self.g=g; self.A=A;self.H=H;self.S=S;self.eta=eta;self.eff=eff;self.local=local;self.mode=mode
        T=A+H;m=g.n-1
        guard=1. if raw else .99995; band=0 if raw else .00002
        z=g.z;r=z.real;x=z.imag
        self.d=d=cp.Parameter((T,K)); self.a=a=cp.Parameter((T,1))
        self.p=p=cp.Variable((T,K));self.q=q=cp.Variable((T,K))
        self.b=b=cp.Variable((A,K));self.f=f=cp.Variable((A,K))
        self.F=F=cp.Variable()
        self.pbase=pbase=cp.Parameter(A)
        C=[b>=0,b<=batt,cp.sum(b,axis=0)<=(soc-.10)*np.sqrt(eff),f>=0,f<=ev]
        dA=d[:A]-b-f
        if H:
            self.c=c=cp.Variable((H,K)); self.h=h=cp.Variable((H,K))
            C+=[c>=0,c<=batt,h>=0,h<=.14,cp.sum(c,axis=0)*eff==cp.sum(b,axis=0),cp.sum(h,axis=0)==cp.sum(f,axis=0)]
            dc=cp.vstack([dA,d[A:]+c+h])
        else:dc=dA
        self.dc=dc
        C+=[p>=eta*dc,p>=dc/eta,cp.sum(p[:A],axis=1)+F<=pbase]
        qlim=np.zeros((T,1))
        if mode in ('R','B'):qlim[A:]=.16
        if mode in ('A','B'):qlim[:A]=.16
        C+=[q<=qlim,q>=-qlim,cp.SOC(np.full(T*K,S*guard),cp.vstack([vec(p),vec(q)]))]
        U=A if local else T
        v=cp.Variable((U,m));J=cp.Variable((U,m));P=cp.Variable((U,m));Q=cp.Variable((U,m))
        M=sp.csc_matrix(g.M);B=sp.csc_matrix(g.B)
        self.sendP=P
        up=v@B.T+(g.par==0).astype(float)[None,:]*g.v0**2
        C+=[P@M==a[:U]@g.pq.real[None,:]+p[:U]@g.H+cp.multiply(r,J),
            Q@M==a[:U]@g.pq.imag[None,:]+q[:U]@g.H+cp.multiply(x,J),
            v==up-2*(cp.multiply(r,P)+cp.multiply(x,Q))+cp.multiply(abs(z)**2,J),
            v>=(.95+band)**2,v<=(1.05-band)**2,J<=(guard*g.limit)**2,cone(P,Q,J,up)]
        if imax:C+=[cone(p[:U],q[:U],np.full((U,K),(S*guard)**2),v[:,g.sites])]
        self.peak=peak
        if peak is not None:
            self.cap=cp.Parameter()
            C+=[P[:,g.par==0][:,0]<=self.cap]
        loss=cp.sum(cp.multiply(r,J))
        self.problem=cp.Problem(cp.Maximize(F if raw else F-1e-5*(cp.sum(p)+loss+.01*cp.sum_squares(q))),C)
    def solve(self,a,d,peak0=None):
        if self.peak is not None:self.cap.value=peak0+self.peak
        self.a.value=a[:,None];self.d.value=d
        self.pbase.value=pw(d[:self.A],self.eta).sum(axis=1)
        try:self.problem.solve(solver=cp.CLARABEL,tol_gap_abs=1e-8,tol_feas=1e-8,tol_gap_rel=1e-8,max_iter=180)
        except cp.SolverError:self.problem.solve(solver=cp.CLARABEL,warm_start=False,tol_feas=1e-8,max_iter=200)
        if self.p.value is None:raise ValueError(self.problem.status)
        # Project solver noise to box and terminal constraints, preserving site neutrality.
        self.rawp=self.p.value.copy()
        self.b.value=np.clip(self.b.value,0,self.batt)
        self.f.value=np.clip(self.f.value,0,self.ev)
        def align(x,target):
            x.value=x.value*np.minimum(1,target/np.maximum(x.value.sum(axis=0),1e-13))
        align(self.b,(self.soc-.10)*np.sqrt(self.eff))
        if self.H:
            self.c.value=np.clip(self.c.value,0,self.batt)
            self.h.value=np.clip(self.h.value,0,.14)
            for x,y,e in [(self.b,self.c,self.eff),(self.f,self.h,1.)]:
                common=np.minimum(x.value.sum(axis=0),y.value.sum(axis=0)*e)
                align(x,common);align(y,common/e)
        self.q.value=np.clip(self.q.value,-.16,.16)
        if self.mode not in ['B','A']:self.q.value[:self.A]=0
        if self.mode not in ['B','R']:self.q.value[self.A:]=0
        D=self.evaluate(a,d)
        # Feasible lower endpoint for high-slack sensitivities with loose upper voltage cone.
        D['backoff']=1.
        if D['a_vmax']>1.05:
            controls=[self.b,self.f,self.q]+([self.c,self.h] if self.H else [])
            orig=[x.value.copy() for x in controls]
            lo,hi=0.,1.
            for j in range(26):
                mid=(lo+hi)/2
                for x,r in zip(controls,orig):x.value=r*mid
                if self.evaluate(a,d)['a_vmax']>1.04999:hi=mid
                else:lo=mid
            for x,r in zip(controls,orig):x.value=r*lo
            D=self.evaluate(a,d);D['backoff']=lo
        info=self.problem._solver_cache['CLARABEL'].get_info()
        D.update(gap=info.gap_abs,primal=info.res_primal,dual=info.res_dual)
        return D
    def evaluate(self,a,d):
        p=pw(self.dc.value,self.eta);q=self.q.value
        g=self.g;A=self.A;H=self.H
        v,j,s,L=g.ac(a,p,q)
        ii=j/g.limit; k=np.hypot(p,q)/self.S/np.minimum(1.,v[:,g.sites])
        base=pw(d,self.eta)
        delivery=(base[:A]-p[:A]).sum(axis=1)
        D=dict(F=delivery.min(),Fmodel=self.F.value.item(),excess=delivery.max()-delivery.min(),lx=np.max(abs(p-self.p.value)),loss=L.sum(),b=self.b.value.sum(),f=self.f.value.sum(),inaccurate=int(self.problem.status!='optimal'))
        for name,sl in [('a',slice(0,A)),('r',slice(A,None))]:
            if name=='r' and H==0:continue
            D.update({name+'_'+k1:val for k1,val in dict(vmin=v[sl].min(),vmax=v[sl].max(),line=ii[sl].max(),conv=k[sl].max(),q=abs(q[sl]).max(),pmax=p[sl].sum(axis=1).max(),weak=v[sl].min(axis=0).argmin()+2,branch=ii[sl].max(axis=0).argmax()+2).items()})
        if H:
            D['balance']=max(abs(self.b.value.sum(axis=0)-self.c.value.sum(axis=0)*self.eff).max(),abs(self.f.value.sum(axis=0)-self.h.value.sum(axis=0)).max())
        self.replay=(base,p,q,v,j,s,L)
        return D
if __name__=='__main__':
    import time
    for n in [33,69]:
        g=Grid(n);a,d=get(22,T=5)
        for H,mode in [(0,'N'),(3,'N'),(3,'R')]:
            m=Model(g,H=H,mode=mode);t=time.time();ans=[]
            for i in range(10):
                D=m.solve(a[i,:2+H],d[i,:2+H])
                if not i: print(D,round(time.time()-t,3));t=time.time()
                ans.append(D['F'])
            print(n,H,mode,np.round(ans,4),round(time.time()-t,3))
