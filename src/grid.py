from functools import lru_cache
import numpy as np
import pandas as pd
from scipy import sparse as sp
K=4
@lru_cache(None)
def data(y):
    a=pd.read_csv(f'input/profiles{y}.csv').values
    x,g=np.split(a,2,axis=1)
    groups=np.array([x[:,i::K].mean(axis=1) for i in range(K)]).T
    L=.025+.17*groups/groups.max(axis=0)
    G=g[:,g.max(axis=0)>0].mean(axis=1)/1000
    A=x.mean(axis=1)
    return (.25+.32*A/A.max()).reshape(365,24),L.reshape(365,24,K),G.reshape(365,24)
def pw(d,e=.97):
    return np.maximum(d/e,e*d)
def get(y,start=16,T=8,pv=.3,load=1.):
    b,l,g=data(y)
    h=slice(start,start+T)
    return load*b[:,h],l[:,h]+.06-pv*g[:,h,None]
class Grid:
    def __init__(self,n,v0=1.025,sites=None,rating=1.):
        self.n=n;self.v0=v0
        b=np.loadtxt(f'input/network{n}.txt',delimiter=',')
        self.pq=(b[1:n,2]+1j*b[1:n,3])/1000
        parent,to=b[n:,:2].astype(int).T-1
        assert np.all(to==np.arange(1,n)) and (parent<to).all()
        self.par=parent
        self.z=(b[n:,2]+1j*b[n:,3])/12.66**2
        self.sites=np.array(sites or {33:[14,18,25,32],69:[18,27,61,65]}[n])-2
        self.H=np.eye(n-1)[self.sites]
        self.B=np.eye(n)[parent,1:]
        self.M=np.eye(n-1)-self.B
        self.D=np.linalg.inv(self.M)
        self.limit=rating*np.maximum(1.00,1.05*abs(self.D.T@self.pq))
    def ac(self,a,p,q):
        # vectorized backward/forward sweep. Input MW and MVAr, positive = demand.
        s=a[...,None]*self.pq+(p+1j*q)@self.H
        v=np.ones_like(s)*self.v0
        for i in range(60):
            j=np.conj(s/v)@self.D
            u=self.v0-(j*self.z)@self.D.T
            if np.max(abs(u-v))<1e-11:break
            v=u
        else:raise ValueError('AC failed')
        return abs(u),abs(j),s,np.sum(abs(j)**2*self.z.real,axis=-1)
if __name__=='__main__':
    for n in (33,69):
        g=Grid(n)
        print(n,g.pq.sum(),g.limit[0])
        for y in (22,20):
            a,d=get(y);p=pw(d)
            for delta in (0,.15,.25):
                v,j,s,loss=g.ac(a,p+delta,0*p)
                print(y,delta,'v',np.quantile(v.min(axis=(1,2)),[0,.1,.5,.9,1]),'vmax',v.max(),'I',np.quantile((j/g.limit).max(axis=(1,2)),[0,.1,.5,.9,1]),'netmin',d.min(),d[:,2:].min())
