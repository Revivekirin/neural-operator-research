"""CPU-only diagnostics from complete validation coefficients at each epoch."""
import csv,json,sys
from pathlib import Path
import numpy as np
import torch
from s41_panel import C,R,sha
sys.path.insert(0,str(R))
from models.conditioned_operator import load_head,reference_qr

D=R/'diagnostics/stage4_conditioned'
A=D/'metrics'
A.mkdir(exist_ok=True)


def load(p):
    return torch.load(p,map_location='cpu',weights_only=True)


def write(path,rows):
    with path.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        wr.writeheader()
        wr.writerows(rows)


def rms(x):
    return np.mean(x*x)**.5


def geometry(T,c,y,m):
    T,c,y=[np.asarray(a,dtype=np.float64) for a in [T,c,y]]
    u,s,v=np.linalg.svd(T,full_matrices=True)
    prob=s/s.sum()
    oracle=np.zeros_like(c)
    for n in range(1,9):
        ids=m.sum(1)==n
        oracle[ids]=np.linalg.pinv(T[:n],rcond=1e-13)@y[ids,:n]
    e=T@c-y
    outside=rms((T@oracle-y)[m])
    inside=rms((T@(c-oracle))[m])
    assert abs(outside**2+inside**2-rms(e[m])**2)<1e-6
    ok=m.all(1)
    projected=u.T@e[ok]
    slope=u.T@np.sign(e[ok])/56
    dirs=[]
    for j in range(8):
        sigma=s[j] if j<len(s) else 0.
        dirs.append(dict(direction=j+1,sigma=sigma,error_rms=rms(projected[:,j]),
                         grad_norm=np.sqrt(7)*rms(slope[:,j]*sigma)))
    return dict(oracle_rmse=outside,in_span_rmse=inside,condition=s[0]/s[-1],
                effective_rank=np.exp(-np.dot(prob,np.log(prob))),
                coeff_norm=np.linalg.norm(c,axis=(1,2)).mean(),
                oracle_norm=np.linalg.norm(oracle,axis=(1,2)).mean(),
                expert_or_teacher_rmse=rms(e[m])),dirs


def audit(path,data):
    key=path.name
    hist=json.loads((path/'history.json').read_text())
    enc,dec,k,seed,mode=key.split('_')
    t=data['o' if mode=='A' else 'e'].numpy()
    m=data['m'].numpy()
    rows,dirs=[],[]
    best=min(hist,key=lambda h:h['mae'])['epoch']
    for h in hist:
        i=h['epoch']
        z=load(path/f'dyn{i}.pt')
        r,d=geometry(z['T'],z['coeff'],t,m)
        assert abs(r['expert_or_teacher_rmse']-h['rmse'])<1e-6
        rows.append(dict(key=key,encoder=enc,decoder=dec,rank=8 if dec=='direct' else k,
                         seed=seed,mode=mode,selected=int(i==best),**h,**r))
        dirs.extend(dict(key=key,epoch=i,**v) for v in d)
    ck=path/'best.pt'
    assert load(ck)['epoch']==best
    rows[best].update(path=str(ck.relative_to(R)),sha256=sha(ck))
    write(A/(key+'_dirs.csv'),dirs)
    write(A/(key+'.csv'),rows)


def stress():
    torch.manual_seed(42)
    rows=[]
    for k in [4,8]:
        u=torch.linalg.qr(torch.randn(8,k,dtype=torch.double))[0]
        probe=torch.randn_like(u)
        for eps in [1.,.01,.0021,.0019,1e-6,1e-12,0.]:
            raw=u.clone()
            raw[:,-1]*=eps
            raw.requires_grad_()
            q,r,c=reference_qr(raw)
            grad=torch.autograd.grad((q*probe).sum(),raw)[0]
            residual=(q.T@q-torch.eye(k)).abs().max().item()
            assert torch.isfinite(grad).all() and residual<1e-5
            rows.append(dict(rank=k,sigma_min=eps,correction=float(c.norm()),
                        grad_norm=float(grad.norm()),orth_error=residual))
    write(D/'stress.csv',rows)


if __name__=='__main__':
    torch.set_num_threads(1)
    data=load(D/'targets0.pt')
    stress()
    for h in sorted(C.glob('*/history.json')):
        if (A/(h.parent.name+'.csv')).exists() and '--force' not in sys.argv:continue
        audit(h.parent,data)
        print(h.parent.name,flush=True)
