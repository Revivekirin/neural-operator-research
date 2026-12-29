"""Independent numerical tests of interval algebra, units, derivatives and masking."""
from s43_metrics import *
from models.integrated_operator import physical,Integrated


def check():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    e=torch.arange(9,dtype=torch.double)*DT
    B=integral(e)
    ids=torch.arange(8,dtype=torch.double)
    q=torch.cos(math.pi*(ids[:,None]+.5)*ids/8)*torch.where(ids==0,8**-.5,.5).double()
    q[:,0]=8**-.5
    torch.testing.assert_close(B,q,atol=1e-12,rtol=0)
    torch.testing.assert_close(B.T@B,torch.eye(8,dtype=torch.double))
    A=torch.randn(8,4,dtype=torch.double,requires_grad=True)
    c=torch.randn(4,3,dtype=torch.double,requires_grad=True)
    y=torch.randn(8,3,dtype=torch.double)
    g=torch.autograd.grad(((B@A@c-y)**2).sum(),(A,c))
    h=torch.autograd.grad(((q@A@c-y)**2).sum(),(A,c))
    gerr=max(float((a-b).abs().max()) for a,b in zip(g,h))
    assert gerr<1e-10
    irregular=torch.tensor([0.,.017,.065,.168,.399,.4],dtype=torch.double,requires_grad=True)
    integ=integral(irregular)
    assert (integ.sum(0)-B.sum(0)).abs().max()<1e-12
    endpoint_grad=torch.autograd.grad(integ[0].sum(),irregular)[0][1]
    assert abs(endpoint_grad-rate(irregular[1]).sum())<1e-10
    net=Integrated('adaptive',4,42)
    x=torch.randn(2,8,7,4096)
    with torch.no_grad():
        net.mod.weight.normal_(0,.2)
        z=net(x)
        assert (net.intervals(e)-z[:,:,:3]).abs().max()<1e-6
        lo=torch.tensor([-.7,-.9,-.8])
        hi=torch.tensor([.9,.8,.9])
        a=physical(net.intervals(e),e,lo,hi)
        b=physical(net.intervals(e[::2]),e[::2],lo,hi)
        torch.testing.assert_close(a[:,::2]+a[:,1::2],b)
        nodes,weights=np.polynomial.legendre.leggauss(12)
        times=torch.tensor((np.arange(8)[:,None]+(nodes+1)/2)*DT)
        v=net.command_rate(times.flatten(),lo.double(),hi.double()).reshape(2,8,12,3)
        numerical=torch.einsum('bijk,j->bik',v,torch.tensor(weights))*DT/2
        torch.testing.assert_close(a,numerical,atol=1e-8,rtol=0)
    result=dict(grid_max=float((B-q).abs().max()),gradient_max=gerr,
                irregular_total_max=float((integ.sum(0)-B.sum(0)).abs().max().detach()),
                nonzero_offset_sum_max_m=float((a[:,::2]+a[:,1::2]-b).abs().max()))
    (D/'algebra.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    import math
    check()
