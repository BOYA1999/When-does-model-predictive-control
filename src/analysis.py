from pathlib import Path
import pandas as pd, numpy as np
out=Path('results')
D=pd.read_csv(out/'daily.csv')
assert D.eligible.sum()==D.F.count()
D['peak_delta']=D.substation_max-D.peak0
normal=D.loc[(D.eligible==1)&~D.arm.isin(['local','circle'])]
assert normal[['a_vmin','r_vmin']].min().min()>=.95-1e-6
assert normal[['a_vmax','r_vmax']].max().max()<=1.05+1e-6
assert normal[['a_line','a_conv','r_line','r_conv']].max().max()<=1+1e-6
assert normal.balance.max()<1e-8
assert (D.F-D.bound).max()<1e-6
print('N, solves, warnings, backoffs',len(D),len(D.dropna(subset=['F'])),D.inaccurate.sum(),(D.backoff<1).sum())
print(normal[['balance','primal','dual','gap','r_line','r_conv','a_vmax']].max())
print('constrained peak overshoot',D[D.arm.isin(['neutral','aligned','n4','n6'])].peak_delta.max())
W=D.pivot(index=['n','y','day'],columns='arm',values='F')
W=W[W.neutral.notna()]
S=D.set_index(['n','y','day','arm'])
key=['n','y'];rng=np.random.default_rng(734)
def ci(x,B=4000,h=7):
    ix=(rng.integers(0,365,size=(B,int(np.ceil(365/h)),1))+np.arange(h))%365
    est=np.nanmean(x.reindex(np.arange(1,366)).values[ix.reshape(B,-1)[:,:365]],axis=1)
    return np.nanquantile(est,[.025,.975])
summ=[];pair=[];screens=[];ops=[]
for (n,y),x in W.groupby(level=key,sort=False):
    x=x.droplevel(key)
    def get(k):return S.loc[n,y].xs(k,level='arm').loc[x.index]
    for k in x.columns:
        u=x[k].dropna()
        if len(u):summ.append([n,y,k,len(u),u.mean(),*u.quantile([.05,.25,.5,.75,.95])])
    for a,b in [('restore','call'),('neutral','restore'),('neutral','call'),('restore','unity'),('wire','restore'),('larger','restore'),('four','restore'),('n4','neutral'),('n6','neutral'),('neutral','nEV0'),('n6','n6EV0'),('neutral','nQ0'),('nWire','neutral'),('nS','neutral'),('aligned','alignedFree'),('aligned','neutral'),('nPV0','neutral'),('matched','neutral'),('matched','nPV0'),('both','restore'),('restore','fixed'),('p250','neutral'),('p500','neutral')]:
        dif=(x[a]-x[b]).dropna()
        pair.append([n,y,a,b,len(dif),dif.mean(),*ci(dif),dif.median(),dif.min(),dif.max(),(dif>.001).sum(),(dif<-.001).sum()])
    u=get('neutral');r=get('restore');l=get('local');z=get('circle')
    ops.append([n,y,len(x),int((r.peak_delta>.001).sum()),r.peak_delta.median(),r.peak_delta.mean(),(r.r_line>.999).sum(),(r.r_conv>.999).sum(),(r.r_vmin<.9501).sum(),((l.r_vmin<.95)|(l.r_line>1)|(l.r_conv>1)).sum(),(z.r_conv>1.00001).sum(),(x.neutral/x['call']).median(),(x.neutral>=.5).sum(),(x.n6>=.5).sum(),(x.aligned>=.5).sum(),u.head_relief.mean(),r.head_relief.mean(),u.f.mean(),u.b.mean(),(x['call']-x.restore>.001).sum(),(x['call']-x.neutral>.001).sum()])
    for k in ['neutral','n6','aligned']:
        s=get(k)
        for target in [.2,.3,.5]:
            t=s.F<target;flag=s['bound']<target
            screens.append([n,y,k,target,len(x),t.sum(),flag.sum(),(flag&~t).sum(),(s['bound']-s.F).median(),(s['bound']-s.F).quantile(.95),(s.naive<s.F-1e-5).sum(),(s.naive<target).loc[~t].sum()])
def tab(rows,cols,file):
    x=pd.DataFrame(rows,columns=cols.split())
    x.to_csv(out/file,index=False)
    return x
summary=tab(summ,'n y arm count mean p05 p25 median p75 p95','summary.csv')
print(summary.pivot(index='arm',columns=['n','y'],values='mean').round(5).to_string())
pairs=tab(pair,'n y arm ref count mean_delta low high median min max gt1kW ltMinus1kW','paired.csv')
print(pairs.query('n==33 and y==22').round(6).to_string(index=False))
measures=tab(ops,'n y N newPeak medianRise meanRise lineBind convBind voltageBind localFail circleFail medianRatio ok500 ok6 okAligned headN headR flexMWh battMWh dropR dropN','mechanisms.csv')
print(measures.round(5).to_string(index=False))
screen=tab(screens,'n y arm target N short flagged falseFlags medianSlack p95Slack naiveBelow naiveFalse','screen.csv')
print(screen.query('target==0.3 or (target==0.5 and arm=="n6")').round(5).to_string(index=False))
print('matched, noPV difference')
print(pairs[(pairs.arm=='matched')|(pairs.arm=='nPV0')].round(6).to_string(index=False))
print('daily states',D.loc[D.F.notna()].apply(lambda r: 2 if r.arm=='call' else 8 if r.arm in ['six','n6','n6EV0'] else 4 if r.arm in ['half','two','n2'] else 6 if r.arm in ['long','four','n4'] else 5,axis=1).sum())
print(D.loc[D.arm.isin(['restore','neutral','n6','aligned','alignedFree','call'])].groupby('arm')[['inaccurate','F']].agg({'inaccurate':'sum','F':'count'}))
