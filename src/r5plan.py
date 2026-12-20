"""R5 admission. Units MW, MVAr and MWh throughout except fields with unit suffix."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from forecast import setdata,check
from mpc import Grid,pw,Model,cp,OUT,np,pd,cf
from time import perf_counter as clock
import sys
from functools import lru_cache
def stack(rows):
    return {k:np.stack([x[k] for x in rows]) for k in rows[0]}
def archive(name):
    with np.load(OUT/(name+'.npz'),allow_pickle=False) as f:return dict(f)
def quant(err):
    return np.maximum(0,np.quantile(err,.9,axis=0))
def scenarios(H,err):
    S=np.maximum(0,H[None,:]-err)
    return S[np.argsort(-S.sum(1),kind='stable')[:25]]
@lru_cache(maxsize=8)
def source5(n,y):
    g,ix,a,L,pv,ev,d,ah,Lh,pvh,ef=setdata(n,y,False)
    dh=Lh+ef-pvh[:,:,None]
    vh=np.zeros(365,bool);headhat=np.zeros((365,8))
    vh[28:],headhat[28:]=check(g,ah[28:],pw(dh[28:]),dh[28:]*0)
    v,head=check(g,a,pw(d),d*0)
    H=head.max(1,keepdims=True)-head
    Hhat=headhat.max(1,keepdims=True)-headhat
    err=Hhat[:,2:]-H[:,2:]
    keep=vh&v
    keep[:56]=False
    cases={}
    for amp in (.5,1.,1.5):
        if amp==1:
            cases[amp]=(a,d,head,v)
        else:
            av=np.maximum(0,ah[28:]+amp*(a[28:]-ah[28:]))
            lng=np.maximum(0,Lh[28:]+amp*(L[28:]-Lh[28:]))
            pvx=np.maximum(0,pvh[28:]+amp*(pv[28:]-pvh[28:]))
            dv=lng+ev[28:]-pvx[:,:,None]
            vv,hh=check(g,av,pw(dv),0*dv)
            cases[amp]=tuple(np.concatenate([b[:28],c]) for b,c in zip((a,d,head,v),(av,dv,hh,vv)))
    common=keep&cases[.5][3]&cases[1.5][3]
    hist=np.zeros((365,5,6))
    for k in range(5):
        t=k+2;decay=.7**np.arange(1,9-t)
        fa=np.maximum(0,ah[28:,t:]+(a[28:,t-1]-ah[28:,t-1])[:,None]*decay)
        fd=dh[28:,t:]+(d[28:,t-1]-dh[28:,t-1])[:,None,:]*decay[None,:,None]
        _,future=check(g,fa,pw(fd),fd*0)
        maximum=np.maximum(head[28:,:t].max(1),future.max(1))
        hist[28:,k,k:]=maximum[:,None]-future-H[28:,t:]
    return g,ah,dh,headhat,Hhat,err,hist,keep,common,cases
def create(g,mode):
    M=Model(g,H=6,ev=.06,peak=0)
    C=M.problem.constraints.copy()
    G=None;X=None
    if mode=='q90':
        G=cp.Parameter(6)
        C+=[M.sendP[2:,g.par==0][:,0]<=G]
    if mode=='recourse':
        G=cp.Parameter((25,6),nonneg=True)
        X=cp.Variable((150,4))
        C+=[X>=0,X<=.2]
        A=np.kron(np.eye(25),np.ones((1,6)))
        repeat=np.tile(np.eye(6),(25,1))
        C+=[A@X==np.ones((25,1))@cp.sum(M.b,axis=0,keepdims=True)/.90,
            cp.sum(X+repeat@M.h,axis=1)<=.97*cp.vec(G,order='C')]
    M.problem=cp.Problem(M.problem.objective,C)
    return M,G,X
def make(job):
    n,y,mode,idx=job
    g,ah,dh,headhat,Hhat,err,hist,keep,common,cases=source5(n,y)
    a,d,head,_=cases[1.]
    M,G,X=create(g,mode)
    rows=[];W=[];t=clock()
    for i in idx:
        if not keep[i]:continue
        st=clock()
        errors=err[i-28:i]
        budget=headhat[i,2:]+np.maximum(0,Hhat[i,2:]-quant(errors))
        room=scenarios(Hhat[i,2:],errors)
        if mode=='q90':G.value=budget
        if mode=='recourse':G.value=room
        z=M.solve(ah[i],dh[i],headhat[i].max())
        seconds=clock()-st
        b,f,c,h,q=[x.value.copy() for x in (M.b,M.f,M.c,M.h,M.q)]
        safe=.97*(b+f).sum(1).min()
        if mode=='recourse':
            rec=X.value.copy().reshape(25,6,4)
            if (abs(rec.sum(1)-b.sum(0)/.9).max()>=1.e-6 or rec.min() < -1e-6 or rec.max()>.200001 or ((rec+h).sum(2)-.97*room).max()>=1e-6):
                print('Cold re-solve for inconsistent recourse',n,y,i+1,flush=True)
                fresh,cap,aux=create(g,mode)
                cap.value=room
                z=fresh.solve(ah[i],dh[i],headhat[i].max())
                seconds=clock()-st
                b,f,c,h,q=[x.value.copy() for x in (fresh.b,fresh.f,fresh.c,fresh.h,fresh.q)]
                safe=.97*(b+f).sum(1).min()
                rec=aux.value.copy().reshape(25,6,4)
            assert rec.min()>=-1e-6 and rec.max()<=.200001
            assert abs(rec.sum(1)-b.sum(0)/.9).max()<1e-6
            assert ((rec+h).sum(2)-.97*room).max()<1e-6
            W.append(dict(n=n,y=y,day=i+1,rec=rec,room=room))
        rows.append(dict(n=n,y=y,day=i+1,admit=mode,safe=safe,b=b,f=f,c=c,h=h,q=q,
            a=a[i],d=d[i],a_hat=ah[i],d_hat=dh[i],base=pw(d[i]),head=head[i],margin=quant(hist[i-28:i]),
            budget=budget,common=common[i],flag=z['inaccurate'],seconds=seconds))
    print('planned',n,y,mode,idx[0],len(rows),round(clock()-t,1),flush=True)
    return rows,W
def main(name,sources):
    jobs=[]
    for n in [69,33]:
        for y in sources:
            for mode in ['recourse','joint','q90']:
                parts=4 if mode=='recourse' else 1
                jobs.extend((n,y,mode,j) for j in np.array_split(np.arange(56,365),parts))
    R=[];W=[]
    with cf.ProcessPoolExecutor(max_workers=int(os.getenv('MPC_WORKERS','12'))) as pool:
        for rows,ww in pool.map(make,jobs):R+=rows;W+=ww
    R.sort(key=lambda x:(x['n'],x['y'],x['day'],x['admit']))
    np.savez_compressed(OUT/(name+'_plans.npz'),**stack(R))
    np.savez_compressed(OUT/(name+'_recourse.npz'),**stack(W))
    frame=pd.DataFrame([{k:r[k] for k in ['n','y','day','admit','safe','common','flag','seconds']} for r in R])
    frame['i']=frame.index
    frame.to_csv(OUT/(name+'_plans.csv'),index=False)
    print(frame.assign(a300=frame.safe>=.3,a500=frame.safe>=.5).groupby(['y','admit']).agg({'i':'size','safe':'mean','a300':'sum','a500':'sum','flag':'sum','common':'sum'}))
    if name=='r5' and (OUT/'target.csv').is_file():
        q=pd.read_csv(OUT/'target.csv')
        q=q[(q.policy=='scaled')&(q.request==.5)]
        v=frame.merge(q,left_on=['n','y','day','admit'],right_on=['n','y','day','method'],validate='one_to_one')
        assert len(v)==2468 and (v.safe_x-v.safe_y).abs().max()<1.e-6
        print('all 2468 shared admission floors match',flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:main('r5',[20,22])
    else:main(sys.argv[1],[int(u) for u in sys.argv[2:]])
