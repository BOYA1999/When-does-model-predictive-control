"""Independent annual R5 reconstruction. Run python verify_r5.py [prefix].
Requires only the profile and network inputs, the prefix's plans, recourse,
outcomes and controls. The independent replay uses no dispatch functions.
The additional future-input probes run the controller on a small subset.
"""
from pathlib import Path
from functools import lru_cache
import sys
from verify_mpc import Nodal, terminal, terr
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
KEY = ['n','y','day']
MODES = ['joint','q90','recourse']
AMPS = (.5,1.,1.5)
NOTES = []
def log(group,metric,value,units='rows'):
    NOTES.append(dict(group=group,metric=metric,value=value,unit=units))

def data(prefix,name):
    with np.load(OUT/f'{prefix}_{name}.npz',allow_pickle=False) as z:
        return dict(z)

def bound(x,upper,tol=1.e-7):
    assert np.isfinite(x).all() and x.min()>=-tol and x.max()<=upper+tol

def same(x,y,tol=1.e-8):
    assert np.shape(x)==np.shape(y), (np.shape(x),np.shape(y))
    e=terr(x,y)
    assert e<tol,e
    return e

@lru_cache(None)
def network(n):
    return Nodal(int(n))

def states(n,a,p,q=None):
    """Nodal replay. Each row may have any number of hourly states."""
    m=network(n)
    if q is None:q=np.zeros_like(p)
    T=a.shape[1]
    head=[];volts=[];li=[];conv=[];residual=0.
    for j in range(0,len(a),180):
        take=slice(j,j+180)
        x=p[take].reshape(-1,4);y=q[take].reshape(-1,4)
        _,v,c,h,res=m.solve(a[take].ravel(),x,y)
        residual=max(res,residual)
        head.append(h.reshape(-1,T))
        vo=v.reshape(-1,T*v.shape[1])
        volts.append(np.c_[vo.min(1),vo.max(1)])
        li.append(c.reshape(-1,T*c.shape[1]).max(1))
        u=np.hypot(x,y)/.4/np.minimum(1.,v[:,m.site-1])
        conv.append(u.reshape(-1,4*T).max(1))
    assert residual<1e-7
    vmin,vmax=np.concatenate(volts).T
    line=np.concatenate(li);converter=np.concatenate(conv)
    ok=(vmin>=.95-1e-7)&(vmax<=1.05+1e-7)&(line<=1.0000001)&(converter<=1.0000001)
    return np.concatenate(head),ok,dict(vmin=vmin,vmax=vmax,line=line,conv=converter),residual

def headroom(x):return x.max(1,keepdims=True)-x

def histories(x):
    # Entry d-28 of a trailing estimation series uses days d-28 through d-1.
    return np.moveaxis(np.lib.stride_tricks.sliding_window_view(x[:-1],28,axis=0),-1,1)

def past90(x):
    # NumPy's default linear q90 on 28 historical errors, rank (28-1)*.9=24.3.
    rank=np.sort(histories(x),axis=1)
    return np.maximum(0,.7*rank[:,24]+.3*rank[:,25])

@lru_cache(None)
def inputs(y):
    raw=pd.read_csv(ROOT/'input'/f'profiles{y}.csv').to_numpy(dtype=float)
    load,pv=np.hsplit(raw,2)
    assert len(load)==8760 and load.shape[1]>=4 and np.isfinite(raw).all()
    grouped=np.column_stack([load[:,j::4].mean(1) for j in range(4)])
    L=.025+.17*grouped/grouped[:672].max(0)
    p=pv[:,pv[:672].max(0)>0].mean(1)*.0003
    av=load.mean(1)
    a=.25+.32*av/av[:672].max()
    def evening(v):
        return v.reshape((365,24)+v.shape[1:])[:,16:]
    def lag(v,step,count):
        return np.mean([v[28-k*step:365-k*step] for k in range(1,count+1)],axis=0)
    a,L,p=map(evening,(a,L,p))
    return a[28:],L[28:],p[28:],lag(a,7,4),lag(L,7,4),lag(p,1,7)

def injection(n,y):
    a,L,p,ah,Lh,ph=inputs(y)
    Dh=Lh+.06-ph[:,:,None]
    D=L+.06-p[:,:,None]
    nominal,eligible,*_=states(n,ah,terminal(Dh))
    ref,valid,*_=states(n,a,terminal(D))
    issued=headroom(nominal)[:,2:]
    true=headroom(ref)[:,2:]
    errors=issued-true
    budget=nominal[28:,2:]+np.maximum(0,issued[28:]-past90(errors))
    shifts=np.maximum(0,issued[28:,None,:]-histories(errors))
    order=np.argsort(-shifts.sum(2),axis=1,kind='stable')[:,:25]
    selected=np.take_along_axis(shifts,order[:,:,None],axis=1)
    # Reconstruct the five rolling issues. Only hours strictly before
    # each issue are used to form that day's prefix and latest residual.
    margin=np.zeros((309,5,6))
    for t in range(2,7):
        w=.7**np.arange(1,9-t)
        vec=np.maximum(0,ah[:,t:]+(a[:,t-1]-ah[:,t-1])[:,None]*w)
        dx=Dh[:,t:]+(D[:,t-1]-Dh[:,t-1])[:,None,:]*w[None,:,None]
        predicted=states(n,vec,terminal(dx))[0]
        rolling=np.c_[ref[:,:t],predicted]
        margin[:,t-2,t-2:]=past90(headroom(rolling)[:,t:]-true[:,t-2:])
    shocks={1.:(a,D,ref)}
    common=eligible&valid
    for factor in (.5,1.5):
        def perturb(pred,actual):return np.maximum(0,pred+factor*(actual-pred))
        ap=perturb(ah,a)
        dp=perturb(Lh,L)+.06-perturb(ph,p)[:,:,None]
        hp,ok,*_=states(n,ap,terminal(dp))
        common=common&ok
        shocks[factor]=(ap,dp,hp)
    return ((eligible&valid)[28:],common[28:],shocks,ah,Dh,nominal,budget,margin,selected)

def check_plans(prefix,P):
    table=pd.read_csv(OUT/f'{prefix}_plans.csv')
    assert np.array_equal(table.i,np.arange(len(table)))
    for k in KEY+['admit','common','flag']:assert np.array_equal(table[k],P[k])
    same(P['safe'],table.safe);same(P['seconds'],table.seconds)
    b,f,c,h,q=[P[k] for k in ('b','f','c','h','q')]
    for x,u in [(b,.2),(f,.06),(c,.2),(h,.14)]:bound(x,u)
    assert abs(q).max()<.1600001 and abs(q[:,:2]).max()<1e-9
    same(.97*(b+f).sum(2).min(1),P['safe'])
    same(b.sum(1),.9*c.sum(1));same(f.sum(1),h.sum(1))
    same(P['base'],terminal(P['d']))
    R=data(prefix,'recourse')
    extras=pd.DataFrame({k:R[k] for k in KEY})
    assert not extras.duplicated(KEY).any()
    rec=table[table.admit=='recourse'].merge(extras.reset_index(),on=KEY,how='outer',validate='one_to_one')
    assert rec.notna().all().all()
    take=rec.sort_values('index').i.to_numpy()
    X=R['rec']
    bound(X,.2,1.e-6)
    E=abs(X.sum(2)-b[take,None].sum(2)/.9).max()
    M=((X+h[take,None]).sum(3)-.97*R['room']).max()
    assert max(E,M)<1e-6
    log('recourse','site-specific scenario schedules',X.shape[0]*25)
    log('recourse','max absolute energy imbalance',E,'MWh')
    log('recourse','max positive scenario overrun',max(0,M),'MW DC')
    assert set(table.n)=={33,69} and set(table.admit)==set(MODES)
    assert not table.duplicated(KEY+['admit']).any()
    assert (table.groupby('y').n.nunique()==2).all()
    cases={};maxG=0.;maxM=0.;maxA=0.;maxR=0.;maxP=0.;maxQ=0.;invalid=0
    for (n,y),group in table.groupby(['n','y']):
        keep,common,shocks,ah,Dh,nominal,budget,margin,selected=injection(n,y)
        cases[n,y]=shocks
        for mode in MODES:
            days=group[group.admit==mode].sort_values('day').day.to_numpy()
            assert np.array_equal(days,np.flatnonzero(keep)+57)
        idx=group.index.to_numpy();d=group.day.to_numpy()-57
        assert np.array_equal(P['common'][idx],common[d])
        maxG=max(maxG,same(P['budget'][idx],budget[d]))
        maxM=max(maxM,same(P['margin'][idx],margin[d]))
        j=extras[(extras.n==n)&(extras.y==y)]
        maxR=max(maxR,same(R['room'][j.index],selected[j.day.to_numpy()-57]))
        a,D,base=shocks[1.]
        d=d+28
        for key,src in [('a',a),('d',D),('a_hat',ah),('d_hat',Dh),('head',base)]:
            maxA=max(maxA,same(P[key][idx],src[d]))
        ac=terminal(Dh[d]+np.concatenate([-b[idx]-f[idx],c[idx]+h[idx]],axis=1))
        head,el,*_=states(n,ah[d],ac,q[idx])
        invalid+=int((~el).sum())
        maxP=max(maxP,(head.max(1)-nominal[d].max(1)).max())
        restricted=(P['admit'][idx]=='q90')
        maxQ=max(maxQ,(head[restricted,2:]-P['budget'][idx[restricted]]).max())
    log('planning','eligible cases',len(table)//3)
    log('planning','eligible for all stress levels',int(P['common'].sum())//3)
    log('planning','solver warnings',P['flag'].sum(),'solves')
    log('planning','max input or baseline difference',maxA,'native')
    log('planning','max Q90 budget difference',maxG,'MW')
    log('planning','max rolling risk margin difference',maxM,'MW')
    log('planning','max historical scenario difference',maxR,'MW')
    log('planning','max positive unscaled forecast peak rise',maxP*1.e6,'W')
    log('planning','max positive Q90 budget overrun',maxQ*1.e6,'W')
    log('planning','unscaled forecast electrical failures',invalid)
    assert max(maxP,maxQ)<1.e-5 and invalid==0
    return cases

def replay(P,C,T,hist):
    i=T.i.to_numpy()
    bid=T.bid.to_numpy()
    amp=T.amp.to_numpy()
    assert np.array_equal(i,C['i'])
    for k in ['bid','amp','policy']:
        assert np.array_equal(T[k],C[k])
    for k in KEY+['admit']:
        assert np.array_equal(T[k],P[k][i])
    assert set(amp).issubset(AMPS) and set(bid).issubset([300,500])
    assert not T.duplicated(['i','amp','bid','policy']).any()
    assert ((amp==1)|((bid==500)&P['common'][i])).all()
    scale=bid*.001/P['safe'][i]
    assert ((scale<=1)&(scale>0)).all()
    b,f,old,h,q=[P[k][i]*scale[:,None,None] for k in ['b','f','c','h','q']]
    c=C['c']
    for x,u in [(b,.2),(f,.06),(c,.2),(h,.14)]:bound(x,u)
    assert abs(q).max()<.1600001 and abs(q[:,:2]).max()<1.e-9
    same(.97*(b+f).sum(2).min(1),bid*.001)
    e=abs(.9*c.sum(1)-b.sum(1)).max(1)
    ev=abs(f.sum(1)-h.sum(1)).max(1)
    assert max(e.max(),ev.max())<1e-7
    soc=.70+np.cumsum(np.concatenate([-b/np.sqrt(.9),c*np.sqrt(.9)],axis=1),axis=1)
    assert soc.min()>=.10-1e-7 and soc.max()<=1+1e-7
    frozen=(T.policy=='frozen').to_numpy()
    same(c[frozen],old[frozen],1.e-9)
    log('dispatch','accepted trajectories',len(i))
    log('dispatch','controlled AC states',len(i)*8,'hours')
    log('dispatch','max battery imbalance',e.max(),'MWh')
    log('dispatch','max EV imbalance',ev.max(),'MWh')
    log('dispatch','min SOC',soc.min(),'fraction')
    log('dispatch','max terminal SOC discrepancy',abs(soc[:,-1]-.7).max(),'fraction')
    a=np.empty((len(i),8));d=np.empty((len(i),8,4));base=np.empty_like(a)
    for (n,y,level),g in T.groupby(['n','y','amp']):
        a0,d0,r0=hist[n,y][level]
        days=g.day.to_numpy()-29
        a[g.index]=a0[days];d[g.index]=d0[days];base[g.index]=r0[days]
    p=terminal(d+np.concatenate([-b-f,c+h],axis=1))
    delivery=(terminal(d)[:,:2]-p[:,:2]).sum(2).min(1)
    assert (delivery>=bid*.001-1.e-8).all()
    head=np.empty_like(a)
    electrical=np.empty(len(i),dtype=bool)
    op={k:np.empty(len(i)) for k in ['vmin','vmax','line','conv']}
    residual=0.
    for n,g in T.groupby('n'):
        j=g.index
        head[j],electrical[j],z,err=states(n,a[j],p[j],q[j])
        for k,v in z.items():op[k][j]=v
        residual=max(residual,err)
    log('dispatch','max nodal mismatch',residual,'MVA')
    log('dispatch','max head discrepancy',same(head,C['head']),'MW')
    rise=head.max(1)-base.max(1)
    log('dispatch','max peak discrepancy',same(rise,T.rise),'MW')
    first=head[:,2]-base.max(1)
    later=head[:,3:].max(1)-base.max(1)
    log('dispatch','physical failures',int((~electrical).sum()))
    log('dispatch','physical failures without overshoot',int(((~electrical)&(rise<=0)).sum()))
    assert np.array_equal(electrical,T.electrical)
    for k,v in dict(**op,peak=base.max(1),real_peak=head.max(1),delivery=delivery,
                    terminal=e,ev_error=ev,reallocated=.5*abs(c-old).sum((1,2)),
                    debt=c.sum((1,2)),deferral=h.sum((1,2))).items():
        if k in T:same(v,T[k],1e-7)
    for key,tol in [('strict',0.),('1 W',1.e-6),('1 kW',.001)]:
        ok=electrical&(rise<=tol)
        flips=ok!=((T.electrical.to_numpy()==1)&(T.rise.to_numpy()<=tol))
        log(key,'classification changes',flips.sum())
        log(key,'accepted and passed',ok.sum())
        log(key,'first hour over peak',(first>tol).sum())
        log(key,'later hours over peak',(later>tol).sum())
        if flips.any():
            assert tol==0 and abs(rise[flips]).max()<1.e-6
            print('Sub-watt sign differences',T.loc[flips,['i','amp','bid','policy','rise']])
    return first,later,rise,electrical

def schedule_checks(prefix,P,C,T,hist):
    need=set()
    for i,capacity in enumerate(P['safe']):
        for bid in (300,500):
            if capacity<bid/1000:continue
            for pol in ['frozen','static','lag','risk','first']:
                need.add((i,bid,1.,pol))
            if prefix=='r5' and bid==500:
                for pol in ['first25','first75']:need.add((i,bid,1.,pol))
                if P['common'][i]:
                    for amp in (.5,1.5):
                        for pol in ['lag','risk','first']:need.add((i,bid,amp,pol))
    got=set(T[['i','bid','amp','policy']].itertuples(index=False,name=None))
    assert got==need and len(T)==len(need), (len(got),len(need),len(T))
    assert np.array_equal(T.common,P['common'][T.i])
    stat=C['status']
    assert stat.shape==(len(T),6) and np.isin(stat,[0,1,2]).all()
    assert np.array_equal((stat==1).sum(1),T['flags'])
    assert np.array_equal((stat==2).sum(1),T['fallback'])
    assert (T.ms>=0).all() and np.isfinite(T.ms).all()
    log('dispatch','reduced accuracy warnings',int((stat==1).sum()),'solves')
    log('dispatch','retained schedules',int((stat==2).sum()),'actions')
    risk=T.policy=='risk'
    first=T.policy.str.startswith('first')
    guarded=risk|first
    assert (stat[~first,5]==0).all()
    assert (T.cap18[~first]==-1.).all() and (T.free18[~guarded]==-1.).all()
    assert (C['cap'][~guarded]==0.).all()
    same(T.charge18,C['c'][:,0].sum(1))
    same(T.charge18[risk],T.free18[risk])
    ref=T.loc[risk].set_index(['i','bid','amp'])
    comp=T.loc[first]
    ix=pd.MultiIndex.from_frame(comp[['i','bid','amp']])
    diff=(ref.loc[ix,'charge18'].to_numpy()-comp.free18.to_numpy())
    log('first','max discrepancy between repeated unrestricted solves',abs(diff).max()*1.e6,'W')
    log('first','repeated unrestricted solves differing by > 1 W',int((abs(diff)>1e-6).sum()))
    u=comp.i.to_numpy()
    b=P['b'][u]*(comp.bid.to_numpy()*.001/P['safe'][u])[:,None,None]
    minimum=np.maximum(0,b.sum(1)/.90-1.).sum(1)
    frac=comp.policy.map({'first':.5,'first25':.25,'first75':.75}).to_numpy()
    expected=np.maximum(minimum,frac*comp.free18.to_numpy())
    same(comp.cap18,expected)
    diff=comp.charge18.to_numpy()-expected
    used=(stat[comp.index,5]!=2)
    log('first','attempted first-hour caps',len(comp))
    log('first','minimum charge overrides',int((minimum>frac*comp.free18.to_numpy()).sum()))
    log('first','first-hour cap solve fallback',int((~used).sum()))
    log('first','all realized caps exceeded by > 1 W',int((diff>1.e-6).sum()))
    log('first','max positive cap discrepancy after successful solve',max(0.,diff[used].max())*1.e6,'W')
    assert diff[used].max()<1.1e-6
    assert (C['cap'].shape==(len(T),5,6))
    maxcap=0.;count=0
    for (n,y,amp),g in T.loc[guarded].groupby(['n','y','amp']):
        # Budgets coincide across admissions, requests and controllers on a given day.
        days,one,row=np.unique(g.day.to_numpy(),return_index=True,return_inverse=True)
        a,d,base=hist[n,y][amp]
        a=a[days-29];d=d[days-29];base=base[days-29]
        take=g.i.to_numpy()[one]
        ah=P['a_hat'][take];dh=P['d_hat'][take]
        cap=np.zeros((len(days),5,6))
        for t in range(2,7):
            decay=.7**np.arange(1,9-t)
            av=np.maximum(0,ah[:,t:]+(a[:,t-1]-ah[:,t-1])[:,None]*decay)
            dv=dh[:,t:]+(d[:,t-1]-dh[:,t-1])[:,None,:]*decay[None,:,None]
            pred=states(n,av,terminal(dv))[0]
            refmax=np.c_[base[:,:t],pred].max(1,keepdims=True)
            cap[:,t-2,t-2:]=np.maximum(pred,refmax-P['margin'][take,t-2,t-2:])
        maxcap=max(maxcap,same(C['cap'][g.index],cap[row]))
        count+=len(g)*5
    log('rolling','budget updates checked',count,'updates')
    log('rolling','max budget discrepancy',maxcap,'MW')

def probe(P):
    """Black-box perturbations. The independent replay never uses these solvers."""
    from r5control import Risk, execute, Grid, state
    first={}
    for i,safe in enumerate(P['safe']):
        if safe>=.5:first.setdefault(tuple(P[k][i] for k in KEY[:2]+['admit']),i)
    assert len(first)==len(set(P['n']))*len(set(P['y']))*len(MODES)
    count=0;worst=0.;budget_err=0.;different=0
    for n in np.unique(P['n']):
        grid=Grid(n)
        pools={T:Risk(grid,T) for T in range(2,7)}
        # Prime once per horizon before comparing cached updates.
        ids=[i for key,i in first.items() if key[0]==n]
        execute(grid,state(P,ids[0],1.,500),'risk',{},pools)
        for i in ids:
            r=state(P,i,1.,500)
            for pol in ['risk','first']:
                c,s,cap,free,b=execute(grid,r,pol,{},pools)
                for k in range(5):
                    t=2+k
                    alt=r.copy()
                    for name in ('a','d','head','base'):
                        alt[name]=r[name].copy()
                        alt[name][t:]=.86*r[name][t:]+(.048 if name in ('a','d') else .079)
                    c2,s2,cap2,free2,b2=execute(grid,alt,pol,{},pools)
                    count+=1
                    length=k+1 if k<4 else 6
                    worst=max(worst,terr(c[:length],c2[:length]),abs(cap-cap2),abs(free-free2))
                    budget_err=max(budget_err,terr(b[:k+1],b2[:k+1]))
                    different+=np.count_nonzero(s[:k+1]!=s2[:k+1])+int(s[5]!=s2[5])
    log('probe','withheld suffix alterations',count,'tests')
    log('probe','max prefix or initial charge cap change',worst,'MW')
    log('probe','max prefix risk budget change',budget_err,'MW')
    log('probe','prefix status changes',different,'actions')
    assert worst<1.e-7 and budget_err<1.e-10 and different==0,(worst,budget_err,different)

def main(prefix):
    NOTES.clear()
    P=data(prefix,'plans')
    hist=check_plans(prefix,P)
    C=data(prefix,'controls')
    T=pd.read_csv(OUT/f'{prefix}_outcomes.csv')
    schedule_checks(prefix,P,C,T,hist)
    first,later,rise,electrical=replay(P,C,T,hist)
    probe(P)
    same(first,T.rise18);same(later,T.rise_after)
    assert np.array_equal(T.strict,(T.rise<=0)&(T.electrical==1))
    assert np.array_equal(T.success,(T.rise<=.001)&(T.electrical==1))
    assert np.array_equal(T.over,T.rise>.001)
    assert (abs(C['head'][np.arange(len(T)),T.peak_hour.to_numpy()-16]-T.real_peak)<1.e-7).all()
    for p,g in T.groupby(['amp','admit','bid','policy']):
        j=g.index
        disp=(rise[j]<=0)&electrical[j]
        log('/'.join(map(str,p)),'strict successes',int(disp.sum()))
    t=pd.DataFrame(NOTES)
    t.to_csv(OUT/f'{prefix}_checks.csv',index=False)
    print(t[~t.group.str.contains('/')].to_string(index=False))

if __name__=='__main__':
    main(sys.argv[1] if len(sys.argv)>1 else 'r5')
