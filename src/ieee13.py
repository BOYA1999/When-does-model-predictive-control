"""IEEE 13-node multiconductor fixed-point AC replay, kV / kA / MVA.
See INPUTS_13.md. Use single BLAS threads for throughput.
"""
from functools import lru_cache
import numpy as np

import json
from pathlib import Path

# Modified operating condition used alongside the balanced feeders.
TAPS = (1.025,)*3
AL = np.exp(2j*np.pi/3)

@lru_cache(maxsize=1)
def parameters():
    path=Path('input/ieee13_network.json')
    if not path.is_file():
        raise FileNotFoundError(f'{path} is required for three-phase flow. See INPUTS_13.md')
    cfg=json.loads(path.read_text(encoding='utf-8-sig'))
    for key in ('kv_ll','sites','ref_taps','codes','branches','distributed_bus',
                'xfm','shunts','loads','distributed'):
        if key not in cfg:
            raise ValueError(f'Missing {key} in {path}')
    if len(set(cfg['sites']))!=4 or len(cfg['ref_taps'])!=3 or not cfg['kv_ll']>0:
        raise ValueError('Expected four distinct sites, three taps and a positive voltage')
    return cfg

def __getattr__(name):
    # Preserve legacy read access without loading data at import.
    if name not in ('VN','KV','SITES','REF_TAPS','CODES','UVW'):
        raise AttributeError(name)
    cfg=parameters()
    if name=='KV':return cfg['kv_ll']
    if name=='SITES':return tuple(cfg['sites'])
    if name=='REF_TAPS':return tuple(cfg['ref_taps'])
    if name=='CODES':return {int(k):v for k,v in cfg['codes'].items()}
    vn=cfg['kv_ll']/np.sqrt(3.)
    return vn if name=='VN' else np.array([1,AL**2,AL])*vn

def sym(values,n):
    y=np.zeros((n,n));y[np.triu_indices(n)]=values
    return y+y.T-np.diag(np.diag(y))

@lru_cache(maxsize=10)
def network(taps,segments):
    if len(taps)!=3 or segments<1:raise ValueError("three post-regulator magnitudes and >=1 load sections required")
    cfg=parameters()
    KV=cfg['kv_ll']
    VN=KV/np.sqrt(3.)
    UVW=np.array([1,AL**2,AL])*VN
    SITES=cfg['sites']
    CODES={int(k):v for k,v in cfg['codes'].items()}
    branches=cfg['branches']
    if not branches or branches[0][0]!='slack' or sum(b[0]=='slack' for b in branches)!=1:
        raise ValueError('Use one three-phase source branch, listed first')
    top=[]
    for a,b,ft,code in branches:
        if b==cfg['distributed_bus']:
            for i in range(segments):
                point=1000+i
                top.append((a,point,(ft/2 if i==0 else ft)/segments,code))
                a=point
            ft=ft/2/segments
        top.append((a,b,ft,code))
    if len({b for _,b,_,_ in top})!=len(top):
        raise ValueError('Each downstream bus must have exactly one parent')
    cond=[];ph={};data=[]
    for a,b,ft,code in top:
        if code=='xfm':
            rpu,xpu,mva=cfg['xfm']
            s='ABC';z=np.eye(3)*complex(rpu,xpu)*KV**2/mva;y=np.zeros((3,3),complex)
        else:
            s,r,x,bb=CODES[code];k=len(s);z=(sym(r,k)+1j*sym(x,k))*(ft/5280)
            y=1j*sym(bb,k)*1e-6*(ft/5280)/2
        ph[b]=s
        cond.extend((b,p) for p in s);data.append((a,b,s,z,y))
    m=len(cond)
    idx={c:i for i,c in enumerate(cond)}
    row=lambda b,s:np.array([idx[b,p] for p in s])
    root=UVW*np.array(taps)
    src=np.array([root['ABC'.index(p)] for b,p in cond])
    A=np.eye(m);Z=np.zeros((m,m),complex);Y=Z.copy();Yhalf=Z.copy()
    for a,b,s,z,y in data:
        j=row(b,s);Z[np.ix_(j,j)]=z;Y[np.ix_(j,j)]+=y;Yhalf[np.ix_(j,j)]=y
        if a=='slack':
            sh_head=y@root
        else:
            i=row(a,s)
            A[j,i]=-1
            Y[np.ix_(i,i)]+=y
    # Fixed shunt banks and line charging are linear, absorbed into the impedance map.
    for b,s,power in cfg['shunts']:
        j=row(b,s);Y[j,j]+=1j*power/VN**2
    D=np.linalg.inv(A);Zb=D@Z@D.T
    M=np.eye(m)+Zb@Y
    Vopen=np.linalg.solve(M,src);Ze=np.linalg.solve(M,Zb)
    # Reference loads. Exponent 0/1/2 denotes constant power/current magnitude/impedance.
    L=[]
    def load(b,s,kw,kvar,exp=0):
        k=np.zeros(m)
        k[idx[b,s[0]]]=1
        if len(s)==2:k[idx[b,s[1]]]=-1
        L.append((k,(kw+1j*kvar)/1e3,exp,KV if len(s)==2 else VN))
    for bus,phases,kw,kvar,exp in cfg['loads']:
        load(bus,phases,kw,kvar,exp)
    for i in range(segments):
        for p,w,var in cfg['distributed']:
            load(1000+i,p,w/segments,var/segments)
    for b in SITES:
        for p in 'ABC':load(b,p,0,0)
    H,power,ex,nom=map(np.array,zip(*L))
    maps=dict(VN=VN,cond=cond,idx=idx,A=A,Z=Z,Y=Y,Yhalf=Yhalf,D=D,root=root,sh_head=sh_head,src=src,Vopen=Vopen,
              Ze=Ze,H=H,power=power,nom=nom,ex=ex,loadZ=H@Ze@H.T,loadV=H@Vopen,product=H@Ze.T,
              three=np.array([row(b,'ABC') for b in ph if ph[b]=='ABC']),
              sites=np.array([row(b,'ABC') for b in SITES]),
              byphase=[np.array([j for j,(_,q) in enumerate(cond) if q==p]) for p in 'ABC'])
    return maps

def _batch(a,p,q,net,full):
    VN=net["VN"]
    H=net['H'];s=a[:,None]*net['power'][None,:]
    s[:,-12:]=np.repeat((p+1j*q)/3,3,axis=1)
    v=net['loadV'][None,:]
    for k in range(80):
        currents=(s/v).conj()*(np.abs(v)/net['nom'])**net['ex']
        u=net['loadV']-currents@net['loadZ'].T
        residue=abs(u-v).max(axis=1)/VN
        if residue.max()<1e-10:break
        v=u
    else:raise ArithmeticError(f'IEEE13 did not converge, max residual {residue.max()}')
    V=net['Vopen']-currents@net['product']
    J=(currents@H+V@net['Y'].T)@net['D']
    head=((J[:,:3]+net['sh_head']).conj()*net['root']).sum(axis=1)
    losses=(J.conj()*(J@net['Z'].T)).real.sum(axis=1)
    balance=abs(head.real-(currents.conj()*(V@H.T)).real.sum(axis=1)-losses)
    # Compare sending and receiving currents of pi sections. All values primary-referred.
    recv=J-V@net['Yhalf'].T
    send=J+(V+J@net['Z'].T)@net['Yhalf'].T
    amps=np.maximum(abs(send),abs(recv))*1000
    abc=np.column_stack([amps[:,ii].max(axis=1) for ii in net['byphase']])
    vm=abs(V)/VN
    v3=V[:,net['three']]
    pos=v3[:,:,0]+AL*v3[:,:,1]+AL**2*v3[:,:,2]
    neg=v3[:,:,0]+AL**2*v3[:,:,1]+AL*v3[:,:,2]
    z=dict(vmin=vm.min(axis=1),vmax=vm.max(axis=1),vuf=100*abs(neg/pos).max(axis=1),
           head=head.real,headq=head.imag,ia=abc[:,0],ib=abc[:,1],ic=abc[:,2],imax=abc.max(axis=1),
           loss=losses,vm=vm[:,net['sites']],residual=residue,p_balance=balance,head_amps=abs(send[:,:3])*1000)
    if full:z.update(V=V,send=send,recv=recv)
    return z

def flow(a,p,q,taps=None,*,segments=10,full=False,batch=1024):
    """a is length N. p, q are N by 4 in MW, MVAr, imports positive. See INPUTS_13.md."""
    a=np.asarray(a,float).reshape(-1);p=np.asarray(p,float);q=np.asarray(q,float)
    if p.shape!=(len(a),4) or q.shape!=p.shape or not len(a):raise ValueError("expected N, N x 4, N x 4")
    net=network(tuple(TAPS if taps is None else taps),segments)
    if len(a)<=batch:return _batch(a,p,q,net,full)
    runs=[_batch(a[i:i+batch],p[i:i+batch],q[i:i+batch],net,full) for i in range(0,len(a),batch)]
    return {k:np.concatenate([d[k] for d in runs]) for k in runs[0]}
