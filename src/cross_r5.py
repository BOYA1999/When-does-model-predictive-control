"""Repeat the primary 500 kW rolling policies with ECOS, retaining the same planning decisions."""
from r5control import *
def work(args):
    n,ids=args;g=Grid(n);D=archive('r5_plans')
    cache={k:Restore(g,k) for k in range(2,7)}
    risk={k:Risk(g,k) for k in range(2,7)}
    R=[]
    for i in ids:
        r=state(D,i,1.,500)
        for pol in ['lag','risk','first']:
            c,stat,first,free,B=execute(g,r,pol,cache,risk,'ECOS')
            e,head=evaluate(g,r,c)
            R.append(dict(i=i,policy=pol,admit=r['admit'],strict=int(e['rise']<=0 and e['electrical']),rise=e['rise'],rise18=head[2]-e['peak'],physical=e['electrical'],flags=(stat==1).sum(),fallback=(stat==2).sum(),cap_fallback=int(stat[5]==2)))
    print(n,ids[0],len(R),flush=True)
    return R
def main():
    D=archive('r5_plans');workers=int(os.getenv('MPC_WORKERS','12'))
    jobs=[(n,ids) for n in (69,33) for ids in np.array_split(np.flatnonzero((D['n']==n)&(D['safe']>=.5)),workers)]
    rows=[]
    with cf.ProcessPoolExecutor(max_workers=workers) as pool:
        for rr in pool.map(work,jobs):rows+=rr
    z=pd.DataFrame(rows)
    base=pd.read_csv(OUT/'r5_outcomes.csv').query('bid==500 and amp==1')
    z=z.merge(base[['i','admit','policy','rise','strict','electrical']],on=['i','admit','policy'],validate='one_to_one',suffixes=['','_base'])
    assert len(z)==3*int((D['safe']>=.5).sum())
    z['flips']=(z.strict!=z.strict_base).astype(int);z['diff_W']=(z.rise-z.rise_base).abs()*1e6
    z.to_csv(OUT/'r5_solver.csv',index=False)
    print(z.groupby(['admit','policy']).agg({'strict':'sum','strict_base':'sum','flips':'sum','flags':'sum','fallback':'sum','cap_fallback':'sum','diff_W':'max'}))
if __name__=='__main__':main()
