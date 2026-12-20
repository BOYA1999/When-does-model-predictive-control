"""Extract aggregate charging envelopes only. Never export user, car or plug identifiers."""
from pathlib import Path
from itertools import product
import pandas as pd, numpy as np,json,hashlib,sys
TZ='America/Los_Angeles'
def load(pages):
    """Read three local page directories. Return in-memory fields and page counts only."""
    if len(pages)!=3:
        raise ValueError('Supply one Caltech directory and two JPL directories')
    seen=set(); rows=[]; sources=[]
    for folder,site in zip(pages, ('caltech','jpl','jpl')):
        root=Path(folder).resolve()
        m=json.loads((root/'download_manifest.json').read_bytes())
        if 'source' in m and m['source'].rstrip('/').split('/')[-1]!=site:
            raise ValueError('Unexpected station order')
        src={'pages':[]}
        for page in m['pages']:
            path=(root/page['file']).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError('Page must be a local file inside the selected directory')
            raw=path.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=page['sha256']:
                raise ValueError('Local page checksum mismatch')
            obs=json.loads(raw)['_items']
            if len(obs)!=page['items']:
                raise ValueError('Page size mismatch')
            src['pages'].append({'items':len(obs)})
            for x in obs:
                if x['_id'] in seen:
                    raise ValueError('Duplicate session')
                seen.add(x['_id'])
                rows.append([site,x['spaceID'],x['connectionTime'],x['disconnectTime'],x['kWhDelivered']])
        if not src['pages']:
            raise ValueError('Empty local manifest')
        sources.append(src)
    d=pd.DataFrame(rows,columns=['site','port','a','z','e'])
    d['port']=d.groupby('site')['port'].transform(lambda c: pd.factorize(c,sort=True)[0])
    if (d.port < 0).any():
        raise ValueError('Missing connector')
    for k in ['a','z']:
        d[k]=pd.to_datetime(d[k],utc=True,format='%a, %d %b %Y %H:%M:%S GMT',
                            errors='coerce').dt.tz_convert(TZ)
    d['e']=pd.to_numeric(d['e'],errors='coerce')
    d['hours']=(d.z-d.a).dt.total_seconds()/3600
    if not ((d.e>0)&(d.hours*10>=d.e)).all():
        raise ValueError('Invalid energy or duration')
    ordered=d.sort_values('a')
    if (ordered.groupby(['site','port']).z.shift()>ordered.a).any():
        raise ValueError('Overlapping occupancy')
    return d,sources

# Which call hours S and recovery hours U are inside the corresponding cut.
# sum(h[U]) - sum(f[complement(S)]) <= sum_j min(baseline_j[S], spare_j[U])
def cuts():
    s=np.array(list(product([0,1],repeat=2))[1:],int)
    u=np.array(list(product([0,1],repeat=6))[1:],int)
    return np.repeat(s,len(u),axis=0),np.tile(u,(3,1))
def calendar(d):
    for key,t0,N in [('caltech','2018-09-01',30),('jpl','2018-09-06',90)]:
        a=d[d.site==key].copy()
        a['building']=pd.Categorical(a.port,categories=sorted(a.port.unique())).codes%4
        for date in pd.date_range(t0,periods=N):
            t=(date+pd.Timedelta(hours=16)).tz_localize(TZ)
            b=a.loc[(a.a<t+pd.Timedelta(hours=8))&(a.z>t)].copy()
            begin=(b.a-t).dt.total_seconds().to_numpy()[:,None]/3600
            end=(b.z-t).dt.total_seconds().to_numpy()[:,None]/3600
            # Partial-hour capacity is exact at 10 kW. Energy in kWh (numerically average kW over a clock hour).
            x=np.arange(9)[None,:]
            available=np.maximum(0,np.minimum(x,end)-begin)
            hours=np.diff(available,axis=1)
            assert np.min(hours,initial=0)>=-1e-10
            for case in ['flat','asap']:
                E=b.e.to_numpy()[:,None]
                u=hours*E/(end-begin) if case=='flat' else np.diff(np.minimum(10*available,E),axis=1)
                cap=np.maximum(10*hours[:,2:]-u[:,2:],0)
                assert np.min(u,initial=0)>-1e-8 and np.max(u-10*hours,initial=0)<1e-8
                yield (key,date.strftime('%Y-%m-%d'),case),b.building.to_numpy(),u,cap,begin[:,0],end[:,0]
def prepare(pages):
    d,m=load(pages);S,U=cuts();rows=[];ev=[];R=[]
    for idx,group,p,c,start,end in calendar(d):
        key,date,scenario=idx
        base=np.zeros((8,4));cut=np.zeros((189,4))
        for i in range(4):
            w=group==i
            base[:,i]=p[w].sum(axis=0)
            cut[:,i]=np.minimum(p[w,:2]@S.T,c[w]@U.T).sum(axis=0)
        ev.append(base/1000);R.append(cut/1000)
        event=start<2;active=(p[:,:2].sum(axis=1)>1e-9)
        v=p[:,:2].sum(axis=1)
        rows.append(dict(site=key,date=date,ref=scenario,overlap=event.sum(),after18=((end>2)&event).sum(),after21=((end>5)&event).sum(),active=active.sum(),kWh16_18=v.sum(),shift3=np.minimum(v,c[:,:3].sum(axis=1)).sum(),shift6=np.minimum(v,c.sum(axis=1)).sum(),recovered6=(active&(c.sum(axis=1)>1e-9)).sum()))
    o=pd.DataFrame(rows)
    o.to_csv('input/ev_days.csv',index=False)
    np.savez_compressed('input/ev_aggregate.npz',reference=np.array(ev),capacity=np.array(R))
    print('Prepared aggregate day-reference combinations:',len(o))


if __name__=='__main__':
    prepare(sys.argv[1:])
