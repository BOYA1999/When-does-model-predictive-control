import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS']:os.environ[k]='1'
from model import *
import sys,time,concurrent.futures as cf
from pathlib import Path
OUT=Path('results')
scenarios=dict(call=dict(H=0,mode='N'),local=dict(local=True,mode='N'),unity=dict(mode='N'),restore={},both=dict(mode='B'),two=dict(H=2),four=dict(H=4),six=dict(H=6),larger=dict(S=.50),wire=dict(rating=1.2),fixed=dict(ev=0),circle=dict(imax=False),lowSOC=dict(soc=.40),noPV=dict(pv=0),lossy=dict(eta=.95,eff=.81),early=dict(start=12),weak=dict(v0=1.015),stiff=dict(v0=1.035),loose=dict(rating=2.),looseN=dict(rating=2.,mode='N'),strong=dict(v0=1.035,rating=1.2),resite=dict(move=1),half=dict(H=3,A=1),long=dict(A=3),night=dict(start=18),tight=dict(rating=.9))
extra=dict(matched=dict(peak=0),aligned=dict(peak=0),alignedFree=dict(),neutral=dict(peak=0),n4=dict(peak=0,H=4),n6=dict(peak=0,H=6),n2=dict(peak=0,H=2),nQ0=dict(peak=0,mode="N"),nWire=dict(peak=0,rating=1.2),nS=dict(peak=0,S=.5),nEV0=dict(peak=0,ev=0),p250=dict(peak=.25),p500=dict(peak=.50),nPV0=dict(peak=0,pv=0),n18=dict(peak=0,start=18),nDay=dict(peak=0,start=12),n6EV0=dict(peak=0,H=6,ev=0))
scenarios.update(extra)
def run(arg):
    n,y,name=arg
    kwargs=scenarios[name].copy()
    sites=None
    if kwargs.pop('move',0):sites={33:[7,12,24,30],69:[9,22,53,62]}[n]
    g=Grid(n,v0=kwargs.pop('v0',1.025),rating=kwargs.pop('rating',1.),sites=sites)
    start=kwargs.pop('start',16);pv=kwargs.pop('pv',.30)
    m=Model(g,**kwargs);T=m.A+m.H
    a,d=get(y,start,T,pv);p=pw(d,m.eta)
    v,j,s,loss=g.ac(a,p,p*0)
    feasible=(v.min(axis=(1,2))>=.95)&(v.max(axis=(1,2))<=1.05)&((j/g.limit).max(axis=(1,2))<=1)&((abs(p)/np.minimum(1.,v[:,:,g.sites])).max(axis=(1,2))<=m.S)
    at,dt=get(y,min(start,16),24-min(start,16),pv)
    pt=pw(dt,m.eta)
    vt,jt,st,lt=g.ac(at,pt,pt*0)
    pt0=st.real.sum(axis=2)+lt
    peak0=pt0.max(axis=1)
    feasible8=(vt.min(axis=(1,2))>=.95)&(vt.max(axis=(1,2))<=1.05)&((jt/g.limit).max(axis=(1,2))<=1)&((abs(pt)/np.minimum(1.,vt[:,:,g.sites])).max(axis=(1,2))<=m.S)
    if name=='matched':
        ar,dr=get(y,16,8,0)
        vr,jr,sr,lr=g.ac(ar,pw(dr),0*dr)
        peak0=(sr.real.sum(axis=2)+lr).max(axis=1)
    if name.startswith('aligned'):
        # Choose the largest 2 h baseline mean among starts leaving 3 h before midnight.
        k=np.argmax(pt0[:,:4]+pt0[:,1:5],axis=1)
        ix=np.arange(365)[:,None],k[:,None]+np.arange(5)
        a,d,v,j,s,loss=at[ix],dt[ix],vt[ix],jt[ix],st[ix],lt[ix]
        feasible=feasible8.copy()
    if name in extra: feasible&=feasible8
    rows=[];checks=[];traces=[]
    for i in range(365):
        row=dict(n=n,y=y,arm=name,day=i+1,eligible=int(feasible[i]),base_v=v[i].min(),base_i=(j[i]/g.limit).max(),base_p=p[i].sum(axis=1).max(),base_loss=loss[i].sum(),eligible8=int(feasible8[i]),peak0=peak0[i],mean_solar=data(y)[2][i,start:start+m.A].mean())
        row['start']=start+k[i] if name.startswith('aligned') else start
        row['mean_solar']=data(y)[2][i,row['start']:row['start']+m.A].mean()
        rows.append(row)
        if not feasible[i]:continue
        try:row.update(m.solve(a[i],d[i],peak0[i]))
        except Exception as e:
            print('ERROR',arg,i,repr(e),flush=True)
            continue
        base,pp,qq,vv,jj,ss,ll=m.replay
        row.update(head_relief=np.min((base[:m.A]-pp[:m.A]).sum(axis=1)+loss[i,:m.A]-ll[:m.A]),flowback=-(pp[:m.A].sum(axis=1)).min(),substation_max=np.max(ss.real.sum(axis=1)+ll),substation_base=np.max(s[i].real.sum(axis=1)+loss[i]))
        if name in extra and name not in ('nDay','alignedFree'):
            # All baseline DC demands in recovery must be nonnegative for this bound.
            assert d[i,m.A:].min()>=0
            lo=(s[i,m.A:].real@g.D)**2/(1.05**2)
            Lmin=lo@g.z.real
            space=peak0[i]+m.peak-(s[i,m.A:].real.sum(axis=1)+loss[i,m.A:])
            Z=(space+loss[i,m.A:]-Lmin).sum()
            Z0=space.sum()
            sf=m.A*K*kwargs.get('ev',.06)/m.eta
            row.update(bound=(m.eff*Z+(1-m.eff)*min(Z,sf))/m.A,naive=(m.eff*Z0+(1-m.eff)*min(Z0,sf))/m.A,headroom=Z0)
        if name in ['neutral','n6','restore','local','unity','four','call','larger','wire','aligned','alignedFree']:
            for t in range(T):
                z=t-m.A
                bb=m.b.value[t] if z<0 else -m.c.value[z]
                f=m.f.value[t] if z<0 else -m.h.value[z]
                traces.append([n,y,name,i+1,row["start"]+t,vv[t].min(),max(jj[t]/g.limit),ll[t],s[i,t].real.sum()+loss[i,t],ss[t].real.sum()+ll[t],*base[t],*pp[t],*qq[t],*bb,*f,*vv[t,g.sites]])
                if name in ('neutral','restore','n6') and i%7==0:
                    checks.append(pd.DataFrame(dict(n=n,case_id=f'{name}_{y}_{i+1}',hour=start+t,bus=np.arange(1,n+1),pmw=np.r_[0,ss[t].real],qmvar=np.r_[0,ss[t].imag],vslack=g.v0,vm_ref=np.r_[g.v0,vv[t]])))
    key=f'{n}_{y}_{name}'
    pd.DataFrame(rows).to_csv(OUT/('day_'+key+'.csv'),index=False)
    if checks:pd.concat(checks).to_csv(OUT/('check_'+key+'.csv'),index=False)
    cols=['n','y','arm','day','hour','vmin','line','loss','sub0','sub']+[k+str(j+1) for k in ['base','p','q','b','f','vm'] for j in range(K)]
    if traces:pd.DataFrame(traces,columns=cols).to_csv(OUT/('trace_'+key+'.csv'),index=False)
    return (key,len(rows),int(feasible.sum()),sum('F' in r for r in rows))
def merge():
    for k,out in [('day','daily'),('trace','dispatch'),('check','check_inputs')]:
        frames=[pd.read_csv(t) for t in sorted(OUT.glob(k+'_*.csv')) if t.name!=out+'.csv']
        pd.concat(frames,ignore_index=True).to_csv(OUT/(out+'.csv'),index=False)
if __name__=='__main__':
    jobs=[(n,y,s) for s in scenarios for n in [33,69] for y in [22,20] if y==22 or s in list(scenarios)[:12] or s in extra]
    if '--merge' not in sys.argv:
        t=time.time()
        with cf.ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS','10'))) as pool:
            fut=[pool.submit(run,j) for j in jobs]
            for f in cf.as_completed(fut):print(round(time.time()-t,1),f.result(),flush=True)
    merge()
