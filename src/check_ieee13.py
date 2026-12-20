"""Independent voltage-form Newton replay and published IEEE-13 comparisons."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
from ieee13 import flow, network, TAPS, parameters

def reference():
    path=Path('input/ieee13_reference.json')
    if not path.is_file():
        raise FileNotFoundError(f'{path} is required for the benchmark. See INPUTS_13.md')
    ref=json.loads(path.read_text(encoding='utf-8-sig'))
    VREF={int(k):v for k,v in ref['voltages'].items()}
    IREF={int(k):v for k,v in ref['currents'].items()}
    if not VREF or not IREF:raise ValueError('Missing benchmark rows')
    aliases={int(k):v for k,v in ref['voltage_alias'].items()}
    target_loss=float(ref['series_loss_kw'])
    cfg=parameters()
    REF_TAPS=tuple(cfg['ref_taps'])
    VN=cfg['kv_ll']/np.sqrt(3.)
    g=network(REF_TAPS,10)
    d=flow([1],np.zeros((1,4)),np.zeros((1,4)),REF_TAPS,full=True)
    V=d['V'][0]
    rows=[]
    for b,(letters,vm,deg) in VREF.items():
        for phase,r,t in zip(letters,vm,deg,strict=True):
            j=g['idx'][aliases.get(b,b),phase]
            a=abs(V[j])/VN;angle=np.angle(V[j],deg=True)
            rows.extend([('voltage_pu',b,phase,r,a,abs(r-a)),('angle_deg',b,phase,t,angle,abs(t-angle))])
    for b,(letters,ia) in IREF.items():
        for phase,r in zip(letters,ia,strict=True):
            # Reference current is measured upstream of the distributed load.
            j=g['idx'][1000 if b==cfg['distributed_bus'] else b,phase]
            a=abs(d['send'][0,j])*1e3
            rows.append(('sending_A',b,phase,r,a,abs(r-a)))
    a=d['loss'][0]*1000.
    rows.append(('total_series_loss_kW',0,'ABC',target_loss,a,abs(target_loss-a)))
    return pd.DataFrame(rows,columns=['quantity','receiving_bus','phase','reference','model','absolute_error'])

def newton(a,p,q,taps=TAPS,segments=10):
    """Direct nodal KCL in rectangular coordinates. No shared iterative updates with flow."""
    g=network(tuple(taps),segments)
    A,Z,Y,H=g['A'],g['Z'],g['Y'],g['H']
    L=A.T@np.linalg.solve(Z,A)
    Ybus=L+Y;source=L@g['src']
    exponent=g['ex'];nom=g['nom']
    s=a*g['power'];s[-12:]=np.repeat((np.array(p)+1j*np.array(q))/3,3)
    V=g['src'].copy()
    for n in range(25):
        w=H@V
        factor=s.conj()*abs(w)**(exponent-2)/nom**exponent
        f=Ybus@V-source+H.T@(factor*w)
        resid=np.max(abs(V*f.conj()))
        if resid<1e-10:break
        t=(exponent-2)*w/(abs(w)**2)
        rx=factor*(1+t*w.real)
        ry=factor*(1j+t*w.imag)
        X=Ybus+(H.T*rx)@H
        W=1j*Ybus+(H.T*ry)@H
        J=np.block([[X.real,W.real],[X.imag,W.imag]])
        dx=np.linalg.solve(J,-np.r_[f.real,f.imag])
        V+=dx[:len(V)]+1j*dx[len(V):]
    else:raise ArithmeticError(f'Newton mismatch {resid}')
    j=np.linalg.solve(Z,A@(g['src']-V))
    root=np.sum(g['root']*np.conj(j[:3]+g['sh_head']))
    return V,root,resid,n

def compare(a,p,q,taps=TAPS):
    """Check arbitrary (N,), (N,4), (N,4) inputs using the two solvers."""
    VN=parameters()['kv_ll']/np.sqrt(3.)
    d=flow(a,p,q,taps,full=True)
    out=[]
    for i,(coef,x,y) in enumerate(zip(a,p,q)):
        v,h,e,it=newton(coef,x,y,taps)
        out.append([coef,*x,*y,np.max(abs(v-d['V'][i]))/VN,abs(h-complex(d['head'][i],d['headq'][i])),e,it])
    return pd.DataFrame(out,columns=['a','p1','p2','p3','p4','q1','q2','q3','q4','max_complex_v_error_pu',
                 'head_error_mva','kcl_error_mva','newton_iterations'])

def main():
    REF_TAPS=tuple(parameters()['ref_taps'])
    out=Path('results')
    out.mkdir(exist_ok=True)
    ref=reference()
    print(ref.groupby('quantity').absolute_error.agg(['size','max','mean']))
    ref.to_csv(out/'ieee13_reference.csv',index=False)
    mx=ref.groupby('quantity').absolute_error.max()
    assert mx.voltage_pu<.0005 and mx.angle_deg<.025 and mx.sending_A<.25 and mx.total_series_loss_kW<.20
    rng=np.random.default_rng(130632)
    n=64
    a=rng.uniform(.25,.57,n)
    p=rng.uniform(-.25,.4,(n,4));q=rng.uniform(-.16,.16,(n,4))
    tab=pd.concat([compare([1.],np.zeros((1,4)),np.zeros((1,4)),REF_TAPS).assign(scenario='benchmark'),
        compare(a,p,q).assign(scenario='nominal'),
        compare(a,p,q,(1.,1.,1.)).assign(scenario='low_tap')],ignore_index=True)
    tab.to_csv(out/'ieee13_newton.csv',index=False)
    print(tab.iloc[:,9:13].max())
    assert tab.max_complex_v_error_pu.max()<1e-7 and tab.head_error_mva.max()<1e-7
if __name__=='__main__':main()
