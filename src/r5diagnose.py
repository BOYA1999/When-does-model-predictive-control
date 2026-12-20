"""Descriptive tests of forecasts and first-hour outcomes. Does not tune or run any policy."""
from r5plan import archive, OUT, np, pd, pw, check, Grid
from r5stats import data
import sys
def main():
    err=[];mov=[]
    for p in (sys.argv[1:] or [s for s in ['r5','ext','field','trim'] if (OUT/(s+'_plans.npz')).exists()]):
        a=archive(p+'_plans')
        _,z=data(p)
        for y in np.unique(a['y']):
            for bid in (300,500):
                sub=z[(z.y==y)&(z.amp==1)&(z.bid==bid)].copy()
                sub['outcome']=np.select([sub.rise18>0,sub.rise_after>0,sub.electrical==0],['first','later','electrical'],'ok')
                for ad in ['joint','q90','recourse']:
                    t=sub[sub.admit==ad].pivot(index='i',columns='policy',values='outcome')
                    for (b,c),n in t.groupby(['risk','first']).size().items():
                        mov.append(dict(y=y,bid=bid,admit=ad,from_risk=b,to_cap=c,n=n))
                rows=[]
                for n in (33,69):
                    filt=(a['y']==y)&(a['n']==n)&(a['admit']=='joint')&(a['safe']>=bid/1000.)
                    if not filt.any():continue
                    g=Grid(int(n))
                    ah,d,h,ar,dr=[a[k][filt] for k in ('a_hat','d_hat','head','a','d')]
                    for t in range(2,7):
                        f=[ah[:,t:],d[:,t:]]
                        coef=.7**np.arange(1,9-t)
                        corr=[np.maximum(0,f[0]+(ar[:,t-1]-ah[:,t-1])[:,None]*coef),f[1]+(dr[:,t-1]-d[:,t-1])[:,None,:]*coef[None,:,None]]
                        est=[check(g,x,pw(v),v*0)[1] for x,v in (f,corr)]
                        e=[1000*(u-h[:,t:]) for u in est]
                        rows.append(np.column_stack([np.abs(x) for v in e for x in (v[:,0],v[:,0]-v[:,1:].mean(1))]))
                a0,a1,b0,b1=np.vstack(rows).mean(0)
                err.append(dict(y=y,bid=bid,calls=sum(map(len,rows))//5,initial_next_kW=a0,lag_next_kW=b0,initial_contrast_kW=a1,lag_contrast_kW=b1))
    pd.DataFrame(mov).to_csv(OUT/'r5_moves.csv',index=False)
    frame=pd.DataFrame(err)
    frame.to_csv(OUT/'r5_mae.csv',index=False)
    print(frame.round(2).to_string(index=False))
if __name__=='__main__':main()
