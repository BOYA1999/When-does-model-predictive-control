"""Re-solve every EV and forecast case flagged by CLARABEL using ECOS.
Usage: python cross_r2.py [workers]. All powers are MW unless stated.
Energy residuals ('balance', 'cut', 'deadline', 'late') use MWh.
Only CLARABEL optimal_inaccurate rows are checked. These are paired solves,
not new input days. Rebuild the same models and project controls as Model.solve
does, then compare delivered relief against the stored nonlinear replays.
The pool counterfactual deliberately lacks individual-car restrictions.
"""
import os, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from forecast import Model, Grid, PerCar, setdata, check, background, baseflow, S, U, np, cp, pd, pw

ROOT=Path(__file__).resolve().parent
@lru_cache(None)
def car_data():
    with np.load('input/ev_aggregate.npz') as z:return z['reference'],z['capacity']

@lru_cache(None)
def inputs(n,y,group,kind):
    g,ix,a,L,pv,ev,d,aa,LL,pvf,ef=setdata(n,y,group=='jpl')
    if kind in ('pv','oracle'):aa=a;LL=L
    if kind in ('load','oracle'):pvf=pv
    if kind=='oracle':ef=ev
    dh=LL+ef-pvf[:,:,None]
    _,head=check(g,a,pw(d),d*0)
    idx=ix[28:]
    hat=np.zeros_like(head)
    _,hat[idx]=check(g,aa[idx],pw(dh[idx]),dh[idx]*0)
    room=head.max(axis=1,keepdims=True)-head
    rp=hat.max(axis=1,keepdims=True)-hat
    return g,a,d,aa,dh,head,hat,room,rp

def guarded_model(g,group,arm,guarded):
    m=Model(g,H=6,ev=0 if group=='jpl' else .06,peak=0)
    C=m.problem.constraints.copy()
    if arm[0]=='3':C+=[m.c[3:]==0]
    if arm[1]=='3':C+=[m.h[3:]==0]
    m.guard=None
    if guarded:
        m.guard=cp.Parameter(6)
        C+=[m.sendP[2:,g.par==0][:,0]<=m.guard]
    m.problem=cp.Problem(m.problem.objective,C)
    return m

def replay(m,a,d):
    # Same box projection and energy alignment as the first solver.
    m.b.value=np.clip(m.b.value,0,m.batt)
    m.f.value=np.clip(m.f.value,0,m.ev)
    def align(x,target):
        x.value=x.value*np.minimum(1,target/np.maximum(x.value.sum(axis=0),1e-13))
    align(m.b,(m.soc-.10)*np.sqrt(m.eff))
    m.c.value=np.clip(m.c.value,0,m.batt)
    m.h.value=np.clip(m.h.value,0,.14)
    for x,y,e in [(m.b,m.c,m.eff),(m.f,m.h,1.)]:
        common=np.minimum(x.value.sum(axis=0),y.value.sum(axis=0)*e)
        align(x,common);align(y,common/e)
    m.q.value=np.clip(m.q.value,-.16,.16)
    m.q.value[:m.A]=0
    z=m.evaluate(a,d)
    if z['a_vmax']>1.05:
        controls=[m.b,m.f,m.q,m.c,m.h]
        orig=[x.value.copy() for x in controls]
        lo,hi=0.,1.
        for _ in range(26):
            mid=(lo+hi)/2
            for x,r in zip(controls,orig):x.value=r*mid
            if m.evaluate(a,d)['a_vmax']>1.04999:hi=mid
            else:lo=mid
        for x,r in zip(controls,orig):x.value=r*lo
        z=m.evaluate(a,d)
    return z

def flags(offer,delivery,rise,physical):
    return dict(offer=offer,delivery=delivery,rise=rise,physical=int(physical),
                offer500=int(offer>=.5),delivery500=int(delivery>=.5),
                rise_gt1kW=int(rise>.001),rise_gt10kW=int(rise>.010),rise_gt50kW=int(rise>.050),
                success500=int(offer>=.5 and delivery>=.5 and physical and rise<=.001))

def process(job):
    (src,n,y,group,arm,method),frame=job
    ev=src=='ev'
    if ev:
        g=Grid(n)
        m=PerCar(g,arm)
        e,caps=car_data()
    else:
        guarded=method.startswith('q')
        g,a,d,aa,dh,head,hat,room,rp=inputs(n,y,group,'joint' if guarded else method)
        m=guarded_model(g,group,arm,guarded)
    rows=[]
    for r in frame.itertuples(index=False):
        i=r.day-1
        rec=dict(source=src,n=n,y=y,day=r.day,group=group,arm=arm,method=method,paired=int(r.paired))
        if ev:
            k=r.idx
            day,at,dt=background(y,r.date)
            assert day==i
            dt=dt+e[k]
            _,base=baseflow(g,at,dt)
            assert abs(base.max()-r.peak0)<1e-10
            ah,dd,cap=at,dt,base.max()
            peak=cap
            if arm.startswith('pool'):m.evR.value=e[k]
            else:m.rhs.value=caps[k]
            phys=(min(r.a_vmin,r.r_vmin)>=.95-1e-7 and max(r.a_vmax,r.r_vmax)<=1.05+1e-7 and max(r.a_conv,r.a_line,r.r_conv,r.r_line)<=1+1e-7)
            ref=flags(r.F,r.F,r.peak_delta,phys)
            rec.update(idx=k,site=r.site,date=r.date,ref=r.ref,Fmodel_clarabel=r.Fmodel,cut_clarabel=r.cut_err,late_b_clarabel=r.late_b,late_h_clarabel=r.late_h)
        else:
            at,dt,ah,dd,cap,peak=a[i],d[i],aa[i],dh[i],hat[i].max(),head[i].max()
            assert abs(peak-r.peak)<1e-10 and abs(cap-r.peak_forecast)<1e-10
            if guarded:
                hist=rp[i-28:i,2:]-room[i-28:i,2:]
                margin=np.maximum(0,np.quantile(hist,float(method[1:])/100,axis=0))
                m.guard.value=hat[i,2:]+np.maximum(0,rp[i,2:]-margin)
            ref=flags(r.offer,r.delivery,r.rise,r.physical)
        rec.update({key+'_clarabel':val for key,val in ref.items()})
        rows.append(rec)
        m.a.value=ah[:,None]
        m.d.value=dd
        m.cap.value=cap
        m.pbase.value=pw(dd[:2]).sum(axis=1)
        try:
            m.problem.solve(solver=cp.ECOS,warm_start=False,abstol=1e-8,reltol=1e-8,feastol=1e-8,max_iters=220)
        except cp.SolverError:
            rec['ecos_status']='solver_error'
            continue
        rec['ecos_status']=m.problem.status
        if m.problem.status not in ('optimal','optimal_inaccurate'):continue
        z=replay(m,ah,dd)
        p=pw(dt+(m.dc.value-dd))
        ok,h=check(g,at,p,m.q.value)
        actual=flags(z['F'],(pw(dt[:2])-p[:2]).sum(axis=1).min(),h.max()-peak,ok)
        rec.update(Fmodel_ecos=z['Fmodel'],balance_ecos=z['balance'],
                   late_b_ecos=m.c.value[3:].sum(),late_h_ecos=m.h.value[3:].sum(),
                   deadline_residual_ecos=max(m.c.value[3:].sum() if arm[-2]=='3' else 0,
                                              m.h.value[3:].sum() if arm[-1]=='3' else 0))
        if ev:
            rec.update(cut_ecos=(U@m.h.value-(1-S)@m.f.value-caps[k]).max(),Fmodel_delta=z['Fmodel']-r.Fmodel)
        for key,val in actual.items():
            rec[key+'_ecos']=val
            if key in ('offer','delivery','rise'):
                rec[key+'_delta']=val-ref[key]
                rec[key+'_absdiff_kW']=1000*abs(val-ref[key])
            else:rec[key+'_flip']=int(val!=ref[key])
    return rows

def main():
    os.chdir(ROOT)
    t=time.time()
    jobs=[]
    for src,name in [('ev','ev_outcomes'),('forecast','forecast')]:
        d=pd.read_csv('results/'+name+'.csv',dtype={'arm':str})
        if src=='ev':
            d=d.assign(group='sessions',method='known',paired=d.eligible)
        else:
            d['paired']=d.assign(both=d.baseOK.eq(1)&d.planOK.eq(1)).groupby(['group','n','y','day']).both.transform('all')
        sub=d[d.inaccurate.eq(1)].assign(source=src)
        jobs+=list(sub.groupby(['source','n','y','group','arm','method']))
        print(src,len(sub),'flagged',int(sub.paired.sum()),'paired',flush=True)
    jobs.sort(key=lambda j:len(j[1])*j[0][1],reverse=True)
    rows=[]
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv)>1 else 5) as pool:
        for i,batch in enumerate(pool.map(process,jobs),1):
            rows+=batch
            if i%10==0:print(i,'/',len(jobs),len(rows),'cases',round(time.time()-t,1),'s',flush=True)
    assert len(rows)==sum(len(d) for _,d in jobs)
    z=pd.DataFrame(rows).sort_values(['source','group','n','y','day','arm','method','idx'])
    z.to_csv('results/cross_r2.csv',index=False)
    print(z.groupby(['source','ecos_status']).size())
    print(z.groupby('source')[['offer_absdiff_kW','delivery_absdiff_kW','rise_absdiff_kW']].quantile([.50,.95,.99,1]))
    print(z.groupby('source')[[k for k in z.columns if k.endswith('_flip')]].sum().to_string())
    print(z.groupby('source')[['deadline_residual_ecos','balance_ecos']].max().to_string())
    print('total seconds',round(time.time()-t,2))

if __name__=='__main__':main()
