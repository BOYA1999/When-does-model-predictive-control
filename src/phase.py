"""Transfer saved AC schedules to a separate IEEE 13-node network. See INPUTS_13.md."""
import os
from pathlib import Path

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[key]='1'
import numpy as np
import pandas as pd
from ieee13 import TAPS, flow
from check_ieee13 import compare
from grid import Grid

OUT=Path(__file__).resolve().parent/'results'
TAP_CASES={'nominal':TAPS, 'low':(1.,1.,1.), 'offset':(1.025,1.0125,1.03125)}
KEY=['experiment','group','ref','method','arm']
TOL=1.e-7
RISE=0.001  # MW
LIMIT=0.5   # MW


def source_traces(tab,a,b,p,q):
    """Recompute original balanced AC import traces in MW for the per-car experiment."""
    sh0=np.empty_like(a)
    sh=np.empty_like(a)
    for n,g in tab.groupby('n'):
        grid=Grid(n)
        for i in range(0,len(g),256):
            j=g.index[i:i+256]
            for dest,pp,qq in [(sh0,b[j],np.zeros_like(b[j])),(sh,p[j],q[j])]:
                _,_,s,loss=grid.ac(a[j],pp,qq)
                dest[j]=s.real.sum(axis=-1)+loss
    return sh0,sh


def controls(experiment):
    """Join on primary keys. Sort deterministically even for process-pool output."""
    ev=experiment=='ev'
    fields=['n','y','arm']+(['idx'] if ev else ['group','method','day'])
    with np.load(OUT/(experiment+'_controls.npz')) as z:
        ids=pd.DataFrame({k:z[k] for k in fields}).sort_values(fields)
        a,b,p,q=[z[k][ids.index] for k in ['a','base','p','q']]
        if not ev:
            sh0,sh=[z[k][ids.index] for k in ['head','real']]
    source=pd.read_csv(OUT/('ev_outcomes.csv' if ev else 'forecast.csv'),dtype={'arm':str})
    if ev:
        source=source[(source.eligible==1)&source.arm.isin(['33','36','63','66'])].copy()
        source['group']=source.site
        source['method']='oracle'
        source['offer']=source['delivery']=source.F
        source['baseOK']=source.eligible
        source['rise']=source.peak_delta
        source['physical']=((source[['a_vmin','r_vmin']].min(axis=1)>=.95-TOL)&
                            (source[['a_vmax','r_vmax']].max(axis=1)<=1.05+TOL)&
                            (source[['a_conv','r_conv','a_line','r_line']].max(axis=1)<=1+TOL)).astype(int)
    else:
        source=source[(source.planOK==1)&source.method.isin(['joint','oracle','q90'])].copy()
        source['ref']=np.where(source.group=='jpl','flat','fixed60')
        source['date']=''
        source['idx']=-1
    source['experiment']=experiment
    names=KEY+['n','y','day','idx','date','baseOK','physical','rise','offer','delivery']
    assert len(ids)==len(source)
    tab=ids.merge(source[names],on=fields,how='left',sort=False,validate='one_to_one')
    assert tab[fields].equals(ids.reset_index(drop=True)) or np.array_equal(tab[fields].values,ids.values)
    assert tab[names].notna().all().all()
    tab=tab[names].rename(columns={'baseOK':'source_baseOK','physical':'source_physical','rise':'source_rise'})
    tab['source_physical']=tab.source_physical.astype(int)
    assert a.shape==(len(tab),8) and p.shape==b.shape==q.shape==(len(tab),8,4)
    assert np.allclose((b[:,:2]-p[:,:2]).sum(axis=2).min(axis=1),tab.delivery,atol=1.e-9,rtol=0)
    if ev:
        sh0,sh=source_traces(tab,a,b,p,q)
    assert np.allclose(sh.max(1)-sh0.max(1),tab.source_rise,atol=1.e-9,rtol=0)
    return tab,a,b,p,q,sh0,sh


def snapshots(a,p,q,taps):
    """Compute screens for each eight-hour trace, including all phases of every site."""
    r=flow(a.ravel(),p.reshape(-1,4),q.reshape(-1,4),taps)
    vm=r['vm'].reshape(*p.shape,3)
    util=np.hypot(p,q)[...,None]/(.4*np.minimum(1.,vm))
    head=r['head'].reshape(-1,8)
    amps=r['head_amps'].reshape(-1,8,3).max(1)
    stats=pd.DataFrame(dict(peak=head.max(1),peak_hour=16+head.argmax(1),
        vmin=r['vmin'].reshape(-1,8).min(1),vmax=r['vmax'].reshape(-1,8).max(1),
        vuf=r['vuf'].reshape(-1,8).max(1),headA=amps.max(1),
        head_A=amps[:,0],head_B=amps[:,1],head_C=amps[:,2],
        util=util.max(axis=(1,2,3)),err=np.abs(r['p_balance']).reshape(-1,8).max(1)))
    assert np.isfinite(stats.to_numpy()).all() and stats.err.max()<1.e-7
    stats['physical']=((stats.vmin>=.95-TOL)&(stats.vmax<=1.05+TOL)&
                       (stats.vuf<=2.)&(stats.headA<=600.)&(stats.util<=1+TOL)).astype(int)
    return stats,head


def replay(data,tap):
    tab,a,b,p,q,sh0,sh=data
    taps=TAP_CASES[tap]
    # Exact repeated inputs across arms, methods and original networks share a reference.
    _,j,inv=np.unique(np.column_stack((a,b.reshape(len(a),-1))),axis=0,
                      return_index=True,return_inverse=True)
    inv=inv.ravel()
    base,h0=snapshots(a[j],b[j],np.zeros_like(b[j]),taps)
    stats,h=snapshots(a,p,q,taps)
    reference=base.iloc[inv].reset_index(drop=True).add_prefix('base_').rename(
        columns={'base_physical':'baseOK'})
    result=pd.concat([tab,reference,stats],axis=1)
    result.insert(0,'tap',tap)
    result['rise']=result.peak-result.base_peak
    result['headDelivery']=(h0[inv,:2]-h[:,:2]).min(1)
    result['matched']=((result.source_baseOK==1)&(result.baseOK==1)).astype(int)
    result['source_pass']=((result.source_physical==1)&(result.source_rise<=RISE)).astype(int)
    result['pass13']=((result.physical==1)&(result.rise<=RISE)).astype(int)
    result['qual13']=((result.pass13==1)&(result.offer>=LIMIT)&
                      (result.delivery>=LIMIT)&(result.matched==1)).astype(int)
    # Evaluate every term at the same hour, the target network's controlled peak.
    ix=np.arange(len(tab)),h.argmax(axis=1)
    source_peak=sh0.max(axis=1)
    result['source_excess']=sh[ix]-source_peak
    result['source_room']=source_peak-sh0[ix]
    result['room13']=result.base_peak-h0[inv][ix]
    result['room_gap']=result.source_room-result.room13
    result['response_gap']=(h[ix]-h0[inv][ix])-(sh[ix]-sh0[ix])
    residual=result.rise-result.source_excess-result.room_gap-result.response_gap
    assert abs(residual).max()<1.e-11
    return result


def summary(d):
    rows=[]
    for key,g in d.groupby(['tap']+KEY,sort=False):
        m=g[g.matched==1]
        a=m[m.source_pass==1]
        rows.append(dict(zip(['tap']+KEY,key),planned=len(g),source_baseOK=g.source_baseOK.sum(),
            baseOK=g.baseOK.sum(),matched=len(m),source_pass=len(a),pass_both=a.pass13.sum(),
            fail_low=(m.vmin<.95-TOL).sum(),fail_high=(m.vmax>1.05+TOL).sum(),
            fail_vuf=(m.vuf>2.).sum(),fail_head=(m.headA>600.).sum(),fail_converter=(m.util>1+TOL).sum(),
            physical=m.physical.sum(),fail_rise=(m.rise>RISE).sum(),pass13=m.pass13.sum(),
            delivered500=(m.delivery>=LIMIT).sum(),qual13=m.qual13.sum(),
            mean_source_excess_kW=1000*m.source_excess.mean(),
            mean_room_gap_kW=1000*m.room_gap.mean(),mean_response_gap_kW=1000*m.response_gap.mean(),
            mean_rise_kW=1000*m.rise.mean(),median_rise_kW=1000*m.rise.median(),
            p95_rise_kW=1000*m.rise.quantile(.95),max_rise_kW=1000*m.rise.max(),
            mean_delivery_kW=1000*m.delivery.mean(),mean_headDelivery_kW=1000*m.headDelivery.mean(),
            vmin=m.vmin.min(),vmax=m.vmax.max(),vuf=m.vuf.max(),headA=m.headA.max(),
            util=m.util.max(),max_balance_MW=m.err.max()))
    return pd.DataFrame(rows)


def check(data,tap):
    """Per stratum, independently solve one reference, one activation and one recovery snapshot."""
    tab,a,b,p,q,_,_=data
    rng=np.random.default_rng(130675)
    tests=[]
    for _,g in tab.groupby(KEY+['n','y'],sort=True):
        i=int(rng.choice(g.index))
        for kind,h in [('reference',rng.integers(8)),('activation',rng.integers(2)),
                       ('recovery',rng.integers(2,8))]:
            tests.append((i,kind,int(h)))
    i,kind,h=map(np.array,zip(*tests))
    ref=(kind=='reference')[:,None]
    sol=compare(a[i,h],np.where(ref,b[i,h],p[i,h]),np.where(ref,0.,q[i,h]),TAP_CASES[tap])
    assert max(sol.max_complex_v_error_pu.max(),sol.head_error_mva.max(),sol.kcl_error_mva.max())<1.e-7
    meta=tab.loc[i,KEY+['n','y','day','idx','date']].reset_index(drop=True)
    return pd.concat([meta.assign(tap=tap,kind=kind,hour=16+h),sol],axis=1)


def main():
    results=[]
    checks=[]
    batches=[controls(s) for s in ('ev','forecast')]
    for tap in TAP_CASES:
        for data in batches:
            results.append(replay(data,tap))
            checks.append(check(data,tap))
            print(tap,results[-1].experiment.iloc[0],len(results[-1]),'checked',len(checks[-1]),flush=True)
    detail=pd.concat(results,ignore_index=True)
    sums=summary(detail)
    newton=pd.concat(checks,ignore_index=True)
    detail.to_csv(OUT/'transfer13.csv',index=False)
    sums.to_csv(OUT/'transfer13_summary.csv',index=False)
    newton.to_csv(OUT/'transfer13_newton.csv',index=False)
    print(newton.iloc[:,-4:].max())
    print(sums.groupby(['tap','experiment'])[['planned','matched','physical','fail_rise','pass13','qual13']].sum())


if __name__=='__main__':
    main()
