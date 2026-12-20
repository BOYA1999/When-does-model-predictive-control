"""Independent replay of balanced MPC dispatch, paired solver and information tests.

Run after python mpc.py and python mpc.py cross.  Only reads archived inputs,
writes results/mpc_checks.csv. The replay constructs the bus admittance from
branch tables, without using grid.Grid.ac, mpc.evaluate or forecast.check.
"""
from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import pandas as pd
from independent import Newton

ROOT=Path(__file__).resolve().parent
O=ROOT/'results'
ROWS=[]
def save(metric,value,unit,group='primary'):
    ROWS.append(dict(group=group,metric=metric,value=value,unit=unit))
def read(file):
    with np.load(O/(file+'.npz'),allow_pickle=False) as z:
        return {k:z[k] for k in z.files}
def terminal(x):
    return np.where(x>=0,x/.97,.97*x)
def terr(x,y):
    return float(np.max(np.abs(x-y)))
class Nodal:
    def __init__(self,n):
        raw=np.loadtxt(ROOT/'input'/('network%d.txt'%n),delimiter=',',encoding='utf-8-sig')
        branches=raw[n:]
        i,j=branches[:,:2].astype(int).T-1
        self.i=i;self.j=j
        self.s0=(raw[:n,2]+1j*raw[:n,3])/1000
        self.site=np.array({33:[14,18,25,32],69:[18,27,61,65]}[n])-1
        self.y=12.66**2/(branches[:,2]+1j*branches[:,3])
        self.A=np.eye(n)[i]-np.eye(n)[j]
        Y=self.A.T@(self.y[:,None]*self.A)
        self.Z=np.linalg.inv(Y[1:,1:])
        self.limit=np.maximum(1.,1.05*abs(np.linalg.solve(-self.A[:,1:].T,self.s0[1:])))
        self.newton=Newton(n)
    def solve(self,a,p,q):
        # Z-bus fixed point, initialized to open circuit. Branch currents
        # come from complex voltage differences, not a loss correction.
        s=a[:,None]*self.s0[None,:]
        s[:,self.site]+=p+1j*q
        v=np.full_like(s,1.025)
        for _ in range(60):
            old=v[:,1:].copy()
            v[:,1:]=1.025-np.conj(s[:,1:]/old)@self.Z.T
            if terr(v[:,1:],old)<1.e-12:break
        else:raise ArithmeticError('Nodal iteration failed')
        line=(v[:,self.i]-v[:,self.j])*self.y
        current=line@self.A
        power=v*np.conj(current)+s
        return s,abs(v[:,1:]),abs(line)/self.limit,power[:,0].real,abs(power[:,1:]).max()
def replay(D,tab,ctrl):
    idx=ctrl['i']
    assert len(tab)==len(idx)==2525*7 and not tab.duplicated(['i','policy']).any()
    assert np.array_equal(tab.i,idx) and np.array_equal(tab.policy,ctrl['policy'])
    assert set(tab.policy)=={'even','frozen','static','refresh','lag','now','perfect'}
    for k in ['n','y','day','method','request']:assert np.array_equal(tab[k],D[k][idx])
    assert (tab.groupby('i').size()==7).all()
    c=ctrl['c']
    b,f,h,q=[D[k][idx] for k in ('b','f','h','q')]
    E=abs(.9*c.sum(1)-b.sum(1)).max(1)
    Eev=abs(f.sum(1)-h.sum(1)).max(1)
    assert E.max()<1.e-7 and Eev.max()<1.e-7
    for data,lim in [(b,.2),(f,.06),(h,.14),(c,.2)]:
        assert np.isfinite(data).all() and data.min()>=-1.e-8 and data.max()<=lim+1.e-8
    assert abs(q).max()<=.1600001 and abs(q[:,:2]).max()<1.e-9
    soc=.70+np.cumsum(np.concatenate([-b/np.sqrt(.9),c*np.sqrt(.9)],1),axis=1)
    assert soc.min()>=.10-1.e-7 and soc.max()<=1.+1.e-7
    mask=tab.policy=='frozen'
    assert np.array_equal(c[mask],D['c'][idx[mask]])
    for flag,code in [('flags',1),('fallback',2)]:
        assert np.array_equal(tab[flag],(ctrl['status']==code).sum(1))
    assert np.isin(ctrl['status'],[0,1,2]).all()
    save('operation rows',len(tab),'rows')
    save('reduced-accuracy flags',int(tab['flags'].sum()),'solves')
    save('retained earlier plan',int(tab.fallback.sum()),'actions')
    save('max battery repayment error',E.max(),'MWh')
    save('max vehicle repayment error',Eev.max(),'MWh')
    save('minimum SOC',soc.min(),'p.u.')
    save('maximum terminal SOC error',abs(soc[:,-1]-.70).max(),'p.u.')
    a=D['a'][idx];d=D['d'][idx];p0=terminal(d)
    p=terminal(d+np.concatenate([-b-f,c+h],axis=1))
    delivered=(p0[:,:2]-p[:,:2]).sum(2).min(1)
    assert (delivered>=tab.request.to_numpy()-1.e-8).all()
    assert terr(p0,D['base'][idx])<1.e-10
    nnew=0;newV=0.;newP=0.;newres=0.;kcl=0.
    vmin,vmax,line,conv=[np.empty(len(tab)) for _ in range(4)]
    H=np.empty((len(tab),8));G=np.empty_like(H)
    for n in (33,69):
        z=Nodal(n)
        choice=np.flatnonzero((D['n']==n)&(D['method']=='joint')&(D['request']==.5))[::16]
        ids=np.flatnonzero(tab.n==n)
        for off in range(0,len(ids),160):
            j=ids[off:off+160]
            s,v,li,feed,err=z.solve(a[j].ravel(),p[j].reshape(-1,4),q[j].reshape(-1,4))
            kcl=max(kcl,err)
            H[j]=feed.reshape(-1,8)
            vmin[j]=v.min(1).reshape(-1,8).min(1)
            vmax[j]=v.max(1).reshape(-1,8).max(1)
            line[j]=li.max(1).reshape(-1,8).max(1)
            conv[j]=(np.hypot(p[j],q[j])/.4/np.minimum(1.,v[:,z.site-1].reshape(-1,8,4))).max((1,2))
            # Independent rectangular Newton subset: every 16th joint 500 kW
            # commitment within each feeder, all seven plans, all eight hours.
            for pos in np.flatnonzero(np.repeat(np.isin(idx[j],choice),8)):
                vm,res,_,supplied=z.newton.solve(s[pos],1.025)
                newV=max(newV,terr(vm[1:],v[pos]))
                newP=max(newP,abs(supplied.real-feed[pos]))
                newres=max(newres,res);nnew+=1
            _,_,_,uncontrolled,err=z.solve(a[j].ravel(),p0[j].reshape(-1,4),np.zeros((len(j)*8,4)))
            G[j]=uncontrolled.reshape(-1,8);kcl=max(kcl,err)
    assert max(newV,newP,newres,kcl)<1.e-7
    save('AC states controlled',H.size,'hourly states')
    save('baseline states by commitment',len(set(idx))*8,'commitment-hour entries')
    save('max nodal residual',kcl,'MVA')
    save('rectangular Newton snapshots',nnew,'hourly states','Newton')
    save('max absolute magnitude discrepancy',newV,'p.u.','Newton')
    save('max absolute sending-power discrepancy',newP,'MW','Newton')
    save('max Newton residual',newres,'MVA','Newton')
    rise=H.max(1)-G.max(1)
    electrical=(vmin>=.95-1.e-7)&(vmax<=1.05+1.e-7)&(conv<=1.0000001)&(line<=1.0000001)
    values=[('undisturbed head',G,D['head'][idx],'MW'),('controlled head',H,ctrl['head'],'MW'),
            ('site delivery',delivered,tab.delivery,'MW'),('peak rise',rise,tab.rise,'MW'),
            ('peak',G.max(1),tab.peak,'MW'),('real peak',H.max(1),tab.real_peak,'MW'),
            ('vmin',vmin,tab.vmin,'p.u.'),('vmax',vmax,tab.vmax,'p.u.'),
            ('line utilization',line,tab.line,'fraction'),('converter utilization',conv,tab.conv,'fraction'),
            ('terminal',E,tab.terminal,'MWh'),('EV energy',Eev,tab.ev_error,'MWh')]
    for k,data,expected,unit in values:
        err=terr(data,expected)
        assert err<1.e-7,(k,err)
        save('max absolute error '+k,err,unit)
    for k,x in [('electrical',electrical),('over',rise>.001),('success',electrical&(rise<=.001))]:
        flips=np.count_nonzero(tab[k].to_numpy()!=x)
        assert flips==0
        save(k+' classification changes',flips,'rows')
    # Tie-sensitive argmax can differ at machine precision. Verify that the
    # archived maximizer is within tolerance of the independent maximum.
    assert np.max(abs(H[np.arange(len(tab)),tab.peak_hour.to_numpy()-16]-H.max(1)))<1.e-7
    target=pd.read_csv(O/'target.csv')
    tt=target.query("policy=='scaled' and dispatch==1")
    k=['n','y','day','method','request']
    f0=tab[mask].merge(tt,on=k,suffixes=('_new','_old'),validate='one_to_one')
    assert len(f0)==2525
    for flag in ('success','over'):assert np.array_equal(f0[flag+'_new'],f0[flag+'_old'])
    assert np.array_equal(f0.electrical,1-f0.invalid)
    assert terr(f0.rise_new,f0.rise_old)<1.e-7
    save('fixed request R2 matches',len(f0),'rows')
    print('Independent replay and Newton subset passed',nnew,flush=True)

def no_future(D):
    from mpc import Grid,Restore,plan
    # One accepted case per feeder, profile, forecast margin and request.
    observed={}
    for i in range(len(D['n'])):
        key=tuple(D[k][i] for k in ('n','y','method','request'))
        observed.setdefault(key,i)
    assert len(observed)==16
    caches={n:{t:Restore(Grid(n),t) for t in range(2,7)} for n in (33,69)}
    # A first Clarabel solve and a subsequent cached update may differ on
    # identical data. Prime each horizon so both trial arms use updates.
    for n,cache in caches.items():
        ix=np.flatnonzero(D['n']==n)[0]
        plan({k:v[ix] for k,v in D.items()},'lag',cache)
    for mode in ['static','refresh','lag','now']:
        worst=0.;count=0;flags=0
        for key,i in observed.items():
            r={k:v[i] for k,v in D.items()}
            cache=caches[key[0]]
            x,s=plan(r,mode,cache)
            # Static uses no observations. Refresh uses the latest completed
            # hour at 18:00. Lag acts before the current hour is observed.
            # Now is granted the current realization, but no later realization.
            tests={'static':[(0,6)],'refresh':[(2,6)],
                   'lag':[(k+2,k+1 if k<4 else 6) for k in range(5)],
                   'now':[(k+3,k+1 if k<4 else 6) for k in range(5)]}[mode]
            for start,length in tests:
                altered=r.copy()
                for k in ('a','d','base','head'):
                    altered[k]=r[k].copy()
                    altered[k][start:]=.81*r[k][start:]+(.012 if k in ('d','base') else .053)
                x2,s2=plan(altered,mode,cache)
                worst=max(worst,terr(x2[:length],x[:length]))
                flags+=np.count_nonzero(s2[:length]!=s[:length])
                count+=1
        save('perturbed suffix trials',count,'tests',mode)
        save('max first-action or committed prefix change',worst,'MW',mode)
        save('prefix status changes',flags,'actions',mode)
        print('Suffix',mode,count,worst,flags,flush=True)
        assert worst<1.e-7 and flags==0

def cross(tab):
    eco=pd.read_csv(O/'cross_mpc.csv')
    new=eco.merge(tab,on=['i','policy','n','y','method','day','request'],suffixes=('_eco','_cla'),validate='one_to_one')
    assert len(new)==len(eco) and (new.method=='joint').all() and (new.request==.5).all()
    for label,g in [('all',new),*new.groupby('policy')]:
        group='ECOS '+label
        save('paired comparisons',len(g),'rows',group)
        save('unique commitments',g.i.nunique(),'rows',group)
        for name in ['success','electrical','over']:
            save(name+' flips',(g[name+'_cla']!=g[name+'_eco']).sum(),'rows',group)
        change=abs(g.rise_eco-g.rise_cla)*1000
        save('max peak change',change.max(),'kW',group)
        save('median peak change',change.median(),'kW',group)
        save('ECOS inaccurate',g.flags_eco.sum(),'solve flags',group)
        save('ECOS fallback',g.fallback_eco.sum(),'actions',group)
        print('ECOS',label,len(g),change.max(),(g.success_cla!=g.success_eco).sum(),flush=True)
if __name__=='__main__':
    os.chdir(ROOT)
    com=read('commit')
    main=pd.read_csv(O/'mpc.csv')
    replay(com,main,read('mpc_controls'))
    cross(main)
    no_future(com)
    pd.DataFrame(ROWS).to_csv(O/'mpc_checks.csv',index=False)
