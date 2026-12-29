"""Fixed Stage 2-B GRU features. Matched SVD coordinates for the coefficient readout."""
from s2_train import data,restore,C,R,torch
from s41_train import D
import csv


@torch.no_grad()
def features(net,x):
    out=[]
    for q in x.split(256):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=net.enc.project(q)
        h=net.enc.context(z.float())[1][0]
        out.append(torch.cat([h,torch.ones_like(h[:,:1])],1))
    return torch.cat(out).double()


def transform(A,W):
    return (A@W.reshape(4,-1)).reshape_as(W)


def compare(seed,tr,va):
    net=restore(C/f'deep4_B_{seed}/epoch20.pt').requires_grad_(False)
    x,h=features(net,tr[0]),features(net,va[0])
    y,m=tr[2].double(),tr[3]
    t,w=va[2].double(),va[3]
    T=net.trunk(net.tau).double()
    W=torch.cat((net.out.weight,net.out.bias[:,None]),1).double()
    u,s,v=torch.linalg.svd(T,full_matrices=False)
    coords=dict(original=(T,torch.eye(4,device='cuda',dtype=T.dtype)),
                rotation=(T@v.T,v),scaling=(u@v,v.T@(s[:,None]*v)),
                full=(u,s[:,None]*v))
    def forward(Z,B,P):
        return B@(Z@P.T).reshape(-1,4,7)
    def step(opt,P,B,i):
        opt.zero_grad(set_to_none=True)
        loss=((forward(x[i],B,P)-y[i]).abs()*m[i,:,None]).sum()/(7*m[i].sum())
        loss.backward()
        opt.step()
    # Only orthogonal rotations preserve Euclidean momentum updates.
    warm=W.clone().requires_grad_()
    opt=torch.optim.SGD([warm],lr=.01,momentum=.9)
    for i in torch.arange(2048,device='cuda').split(256):
        step(opt,warm,T,i)
    velocity=opt.state[warm]['momentum_buffer'].clone()
    for method in ['adamw','sgd','sgd_inherited','sgd_restart']:
        for name,(B,A) in coords.items():
            if method.startswith('sgd_') and name not in ['original','rotation']:
                continue
            initial=warm.detach() if method.startswith('sgd_') else W
            P=transform(A,initial).requires_grad_()
            discrepancy=(forward(h,B,P)-forward(h,T,initial)).abs().max().item()
            assert discrepancy<1e-10
            opt=(torch.optim.AdamW([P],lr=.00045) if method=='adamw'
                 else torch.optim.SGD([P],lr=.01,momentum=.9))
            if method=='sgd_inherited':
                opt.state[P]['momentum_buffer']=transform(A,velocity)
            g=torch.Generator(device='cuda').manual_seed(seed)
            for ep in range(4):
                if ep:
                    for i in torch.randperm(len(x),generator=g,device='cuda').split(256):
                        step(opt,P,B,i)
                d=(forward(h,B,P.detach())-t)[w]
                rows.append(dict(seed=seed,coordinate=name,optimizer=method,epoch=ep,
                    condition=float(torch.linalg.cond(B)),initial_max=discrepancy,
                    mae=float(d.abs().mean()),rmse=float(d.square().mean().sqrt())))
            print(seed,name,method,rows[-1]['rmse'])


if __name__=='__main__':
    tr,va=map(data,['train_nonoverlap','validation'])
    assert not tr[-1]&va[-1]
    rows=[]
    for seed in (42,43,44):
        compare(seed,tr,va)
    with (R/'tables/stage4_coordinate_controls.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
