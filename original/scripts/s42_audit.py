"""Compare validation subspaces with the protocol-specific training POD."""
from s42_common import *
import numpy as np

torch.set_num_threads(1)
data=load(D/'targets0.pt')
m=data['m']
ok=m.all(1)
ids=[m.sum(1)==i for i in range(1,9)]
G=D/'geometry'
G.mkdir(exist_ok=True)


def rms(x):
    return float(x.square().mean().sqrt())


def project(T,y):
    c=torch.empty(len(y),T.size(-1),7,dtype=y.dtype)
    for n,idx in enumerate(ids,1):
        A=T[:n] if T.ndim==2 else T[idx,:n]
        c[idx]=torch.linalg.pinv(A,rtol=1e-13)@y[idx,:n]
    return c,T@c


def span(T):
    spectrum=torch.linalg.svdvals(T.transpose(1,2).reshape(-1,8))
    energy=spectrum.square()
    mass=energy/energy.sum()
    return int((spectrum>1e-5*spectrum[0]).sum()),int((mass.cumsum(0)<.99).sum())+1,float(1/mass.square().sum())


def analyze(path):
    enc,dec,k,s,mode=path.name.split('_')
    hist,best=history(path)
    y=data['o' if mode=='A' else 'e'].double()
    rows=[]
    for h in hist:
        i=h['epoch']
        if i not in (0,1,(len(hist)-1)//2,len(hist)-1,best): continue
        z=load(path/f'dyn{i}.pt')
        T,w,d=frame(dec,z)
        c=z['coeff'].double()
        pred=T@c
        delta=(pred-y)[m]
        assert abs(rms(delta)-h['rmse'])<2e-6,(path,rms(delta),h)
        row=dict(key=path.name,epoch=i,selected=int(i==best),actual_rmse=rms(delta))
        if dec in ('mlp','coord','direct'):
            row['output_rank'],row['output_rank99'],row['output_participation']=span(pred)
            rows.append(row)
            continue
        if mode in ('A','C'):
            P=load(PREV/f'step_pod_4_{s}_A/dyn0.pt')['T'].double()
        elif k=='8':
            P=z['base'].double()
        else:
            P=load(C/f'step_identity_{k}_{s}_B/dyn0.pt')['base'].double()
        U=torch.linalg.qr(T)[0]
        Q=torch.linalg.qr(P)[0]
        sv=torch.linalg.svdvals(T)
        angles=torch.linalg.svdvals(Q.T@U).clamp(0,1).acos().rad2deg()
        distances=torch.linalg.matrix_norm(U@U.transpose(-2,-1)-Q@Q.T)
        cond=sv[...,0]/sv[...,-1]
        oc,op=project(T,y)
        residual=(op-y)[m]
        within=(pred-op)[m]
        assert abs(rms(residual)**2+rms(within)**2-rms(delta)**2)<1e-6
        stats=dict(singular=sv,condition=cond,angles_deg=angles,projector_fro=distances,
                   coeff_norm=torch.linalg.matrix_norm(c),oracle_norm=torch.linalg.matrix_norm(oc),
                   oracle_sse=((op-y)*m[:,:,None]).square().sum((1,2)),
                   prediction_sse=((pred-y)*m[:,:,None]).square().sum((1,2)),
                   within_sse=((pred-op)*m[:,:,None]).square().sum((1,2)))
        if w is not None:
            stats['warp_max']=w.abs().amax(1)
        if d is not None:
            stats['modulation']=torch.linalg.matrix_norm(d)
        row.update(oracle_rmse=rms(residual),in_span_rmse=rms(within),
            sigma_min=float(sv[..., -1].min()),condition=float(cond.mean()),max_condition=float(cond.max()),
            mean_max_angle=float(angles[..., -1].mean()),projector_fro=float(distances.mean()),
            coeff_norm=float(stats['coeff_norm'].mean()),oracle_norm=float(stats['oracle_norm'].mean()),
            modulation=float(stats['modulation'].mean()) if d is not None else 0,
            warp_max_mean=float(stats['warp_max'].mean()) if w is not None else 0)
        for j,q in enumerate(sv.reshape(-1,sv.size(-1)).mean(0)):
            row[f'sigma{j+1}']=float(q)
        if i==best:
            row['output_rank'],row['output_rank99'],row['output_participation']=span(pred)
            row['basis_rank'],row['basis_rank99'],row['basis_participation']=span(U.expand(len(y),-1,-1))
            row['local_rank']=T.size(-1)
            if T.ndim==3:
                order=torch.randperm(len(y),generator=torch.Generator().manual_seed(2026))
                alt=T[order]
                row['shuffled_oracle_rmse']=rms((project(alt,y)[1]-y)[m])
                row['shuffled_actual_rmse']=rms((alt@c-y)[m])
                row['reference_oracle_rmse']=rms((project(P,y)[1]-y)[m])
                stats['order']=order
            np.savez(G/(path.name+'.npz'),**{k:v.numpy() for k,v in stats.items()})
        rows.append(row)
    write(G/(path.name+'.csv'),rows)


if __name__=='__main__':
    for path in paths():
        if (G/(path.name+'.csv')).exists() and '--force' not in sys.argv:continue
        analyze(path)
        print(path.name,flush=True)
