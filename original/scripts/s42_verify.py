from s42_train import data
from s42_common import *


@torch.no_grad()
def verify():
    x,o,e,m,_=data('validation')
    ref=load(D/'targets0.pt')
    prior=load(R/'diagnostics/stage4_conditioned/targets0.pt')
    for k,v in zip(('o','e','m'),(o,e,m)):
        assert torch.equal(v.cpu(),ref[k]) and torch.equal(ref[k],prior[k])
    records=[]
    for path in paths():
        net=load_head(path/'best.pt')
        enc,dec,k,s,mode=path.name.split('_')
        hist,i=history(path)
        assert load(path/'best.pt')['epoch']==i
        y=o if mode=='A' else e
        p=torch.cat([net(q) for q in x.split(256)])
        err=(p-y)[m]
        mae=float(err.abs().mean())
        rmse=float(err.square().mean().sqrt())
        assert abs(mae-hist[i]['mae'])<1e-6 and abs(rmse-hist[i]['rmse'])<1e-6
        grid=subset=''
        if dec in ADAPT:
            q=torch.tensor([.3,.1,.81,.95],device='cuda')
            joint=net(x[:16],torch.cat([net.u,q]))
            grid=float((net(x[:16])-joint[:,:8]).abs().max())
            subset=float((net(x[:16],q)-joint[:,8:]).abs().max())
            assert max(grid,subset)<1e-5
            if mode!='C':
                z=load(path/'dyn0.pt')
                T,_,_=frame(dec,z)
                assert float((T-z['base']).abs().max())<1e-6
        records.append(dict(key=path.name,epoch=i,mae=mae,rmse=rmse,grid=grid,subset=subset,
                            sha256=sha(path/'best.pt')))
    write(D/'reload.csv',records)
    print(len(records),'checkpoints verified')


def test():
    torch.manual_seed(42)
    rows=[]
    u=torch.linspace(0,1,501,dtype=torch.double)
    w=warp(u,torch.linspace(-20,20,101,dtype=torch.double)[:,None])
    assert (w[:,0]==0).all() and (w[:,-1]==1).all() and (w.diff()>0).all()
    assert (w-u).abs().max()<=.2
    for k in (2,4,8):
        P=torch.linalg.qr(torch.randn(8,k,dtype=torch.double))[0]
        for scale in (0.,.1,1.,100.):
            z=(scale*torch.randn(32,k+8,dtype=torch.double)).requires_grad_()
            T,delta=deform(P,z,True)
            q,r=torch.linalg.qr(P+delta)
            sign=r.detach().diagonal(dim1=1,dim2=2).sign()[:,None,:]
            diff=float((T.detach()-q.detach()*sign).abs().max())
            assert diff<1e-10
            probe=torch.randn_like(T)
            g=torch.autograd.grad((T*probe).sum(),z,retain_graph=True)[0]
            ref=torch.autograd.grad((q*sign*probe).sum(),z)[0]
            grad_error=float((g-ref).abs().max())
            assert torch.isfinite(g).all() and grad_error<1e-9
            rows.append(dict(k=k,scale=scale,qr_error=diff,grad_error=grad_error,grad_norm=float(g.norm())))
    write(D/'qr_checks.csv',rows)


if __name__=='__main__':
    test()
    verify()
