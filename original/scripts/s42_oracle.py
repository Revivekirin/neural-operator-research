"""Target-informed bounded searches on complete validation chunks only."""
from s42_common import *
import math


def project(T,y):
    # All complete frames here have full column rank.
    b=T.transpose(-2,-1)
    return T@torch.linalg.solve(b@T,b@y)


def mse(T,y):
    return (y-project(T,y)).square().mean((1,2))


def optimize(P,z,y,dec):
    u=torch.arange(8,dtype=z.dtype)/7
    warp_case=dec=='warp'
    def basis(q):
        return cubic(P,warp(u,q)) if warp_case else deform(P,q,True)[0]
    best=mse(basis(z),y)
    state=z.clone()
    def offer(q,loss):
        ids=loss<best
        best[ids]=loss[ids]
        state[ids]=q.expand_as(state)[ids]
    if warp_case:
        # Global one-dimensional grid plus the predicted value.
        for a in torch.linspace(-.999,.999,101,dtype=z.dtype):
            q=a.atanh().reshape(1,1)
            offer(q,mse(basis(q),y))
    else:
        offer(torch.zeros_like(z),mse(P,y))
        # Use a feasible target-informed starting direction as well as the prediction.
        residual=y-P@(P.T@y)
        left,_,vh=torch.linalg.svd(residual@(P.T@y).transpose(1,2),full_matrices=False)
        init=torch.cat([left[:,:,0],vh[:,0,:]],1)
        for start in (z,init):
            q=start.clone().requires_grad_()
            opt=torch.optim.Adam([q],lr=.12)
            for i in range(40):
                opt.zero_grad()
                T=basis(q)
                d=y-T@(T.transpose(1,2)@y)
                loss=d.square().mean((1,2))
                offer(q.detach(),loss.detach())
                loss.sum().backward()
                opt.step()
    return state


if __name__=='__main__':
    torch.set_num_threads(1)
    data=load(D/'targets0.pt')
    valid=data['m'].all(1)
    y=data['e'][valid].double()
    out=D/'oracle'
    out.mkdir(exist_ok=True)
    for path in paths():
        enc,dec,k,s,m=path.name.split('_')
        if dec not in ('warp','raw','conditioned') or k=='8' or m=='A':continue
        dest=out/(path.name+'.pt')
        if dest.exists():continue
        _,i=history(path)
        snap=load(path/f'dyn{i}.pt')
        P,z=snap['base'].double(),snap['z'][valid].double()
        q=optimize(P,z,y,dec)
        torch.save(dict(q=q,checkpoint=sha(path/'best.pt')),dest)
        print(path.name,flush=True)
