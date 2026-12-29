"""Offline diagnostics in float64 on the actual floating-point trunk outputs."""
from s2_train import R,C,D,torch,restore,data
from s4_train import D as OUT, orthogonalize
import numpy as np
import csv, hashlib


def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rms(x):
    return np.sqrt(np.mean(x*x))


def norms(x):
    return np.linalg.norm(x,axis=(1,2))


def audit(key,epoch,scope,T,c,y,m):
    T,c,y=[np.asarray(q,dtype=np.float64) for q in (T,c,y)]
    u,s,v=np.linalg.svd(T,full_matrices=False)
    p=T@c
    d=(p-y)[m]
    prob=s/s.sum()
    info=dict(key=key,epoch=epoch,scope=scope,n=len(y))
    vals=dict(**info,rank=len(s),numeric_rank=np.linalg.matrix_rank(T),
              effective_rank=np.exp(-prob@np.log(prob)),condition=s[0]/s[-1],
              spectrum=' '.join(map(str,s)),branch_norm=norms(c).mean(),
              branch_p95=np.percentile(norms(c),95),rmse=rms(d),mae=np.abs(d).mean(),
              svd_max=np.abs(u@((s[:,None]*v)@c)-p).max())
    assert vals['svd_max'] < 1e-10
    methods=[('pinv',1e-13)]
    if scope=='validation':
        methods += [('pinv',q) for q in (1e-8,1e-5,1e-3,1e-2,1e-1)]
        methods += [('ridge',q) for q in (1e-5,1e-3,1e-2,1e-1)]
    parts=[]
    for length in np.unique(m.sum(1)):
        rows=m.sum(1)==length
        a,b,h=np.linalg.svd(T[:length],full_matrices=False)
        parts.append((rows,a.T@y[rows,:length],b,h))
    for method,q in methods:
        z=np.empty_like(c)
        for rows,target,b,h in parts:
            gain=np.where(b>b[0]*q,1/b,0.) if method=='pinv' else b/(b*b+(q*s[0])**2)
            z[rows]=(h.T*gain)@target
        err=(T@z-y)[m]
        measures=dict(oracle_rmse=rms(err),oracle_norm=norms(z).mean(),
                      oracle_p95=np.percentile(norms(z),95),oracle_max=norms(z).max(),
                      coeff_rmse=rms(c-z))
        if method=='pinv' and q==1e-13:
            vals.update(measures)
            vals['in_span_rmse']=rms((T@(c-z))[m])
            assert abs(vals['rmse']**2-rms(err)**2-vals['in_span_rmse']**2)<1e-7
        if scope=='validation':
            sweep.append(dict(**info,method=method,relative=q,**measures))
    # Complete sequences give a common orthonormal temporal coordinate system.
    ok=m.all(1)
    e=(p-y)[ok]
    full=np.linalg.svd(T,full_matrices=True)[0]
    proj=full.T@e
    l1=full.T@np.sign(e)/56
    assert np.allclose(rms(e),rms(proj))
    for j in range(8):
        sigma=s[j] if j<len(s) else 0.
        directions.append(dict(**info,complete=int(ok.sum()),direction=j+1,sigma=sigma,
            in_basis=j<len(s),error_rms=rms(proj[:,j]),
            error_share=np.sum(proj[:,j]**2)/np.sum(proj**2),
            target_rms=rms((full[:,j]@y[ok])),
            branch_rms=rms(v[j]@c[ok]) if sigma else '',
            oracle_rms=rms(full[:,j]@y[ok])/sigma if sigma else '',
            grad_l1_norm=np.linalg.norm(l1[:,j]*sigma)/np.sqrt(ok.sum()),
            grad_half_mse_norm=np.linalg.norm(proj[:,j]*sigma/56)/np.sqrt(ok.sum()),
            orth_grad_l1_norm=np.linalg.norm(l1[:,j])/np.sqrt(ok.sum()) if sigma else ''))
    history.append(vals)
    return vals


@torch.inference_mode()
def predict(net,v):
    ys,cs=[],[]
    for q in v.split(256):
        ys.append(net(q))
        cs.append(net.coeff)
    return torch.cat(ys),torch.cat(cs)


if __name__=='__main__':
    v,a,b,w,_=data('validation')
    history,directions,sweep,checks=[],[],[],[]
    prior={r['key']:r for r in csv.DictReader((R/'tables/stage2b_oracle.csv').open()) if r['basis']=='learned'}
    for row in csv.DictReader((R/'tables/stage2b_checkpoints.csv').open()):
        key=row['key']
        name,mode,seed=key.split('_')
        if not name.startswith(('deep','pod')):
            continue
        path=R/row['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
        net=restore(path)
        y=(a if mode=='A' else b).cpu().numpy()
        pred,c=predict(net,v)
        T=net.T
        vals=audit(key,int(row['epoch']),'validation',T.cpu(),c.cpu(),y,w.cpu().numpy())
        if key in prior:
            assert abs(vals['rmse']-float(prior[key]['actual_rmse']))<1e-6
            assert abs(vals['oracle_rmse']-float(prior[key]['rmse']))<1e-6
        U=orthogonalize(net,T)
        _,new=predict(net,v)
        diff=(U@new-pred).abs().max().item()
        assert diff<1e-5
        checks.append(dict(key=key,svd64_max=vals['svd_max'],folded32_max=diff,
                           orth_condition=torch.linalg.cond(U.double()).item()))
        for ep in range(11 if mode=='C' else 21):
            snap=torch.load(D/f'{key}_{ep:02}.pt',map_location='cpu',weights_only=True)
            target=snap['oft' if mode=='A' else 'expert'].numpy()
            assert np.array_equal(target,y[snap['indices'].numpy()])
            audit(key,ep,'snapshot',snap['basis'],snap['coeff'],target,snap['valid'].numpy())
        print(key,vals['rmse'],diff)
    write(OUT/'audit.csv',history)
    write(OUT/'regularization.csv',sweep)
    write(OUT/'equivalence.csv',checks)
    write(R/'tables/stage4_singular_directions.csv',directions)
