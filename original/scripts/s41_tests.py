"""Cheap tests for the reference transform and coordinate controls."""
from s41_audit import D, R, load, write
from models.conditioned_operator import reference_qr,Operator
import csv,torch

torch.set_num_threads(1)
torch.manual_seed(42)
rows=[]
for k in (4,8):
    for eps in [1.,.001,0.]:
        a=torch.randn(8,k,dtype=torch.double)
        a[:,1]=a[:,0]+eps*a[:,1]
        a.requires_grad_()
        q,r,c=reference_qr(a)
        torch.testing.assert_close(q.double()@r,a+c,atol=1e-6,rtol=1e-6)
        probe=torch.randn_like(q)
        g=torch.autograd.grad((q*probe).sum(),a)[0]
        assert torch.isfinite(g).all()
        diff=''
        if not c.any():
            # Central difference in the ordinary differentiable region.
            b=torch.randn_like(a)
            h=1e-3
            fd=((reference_qr(a+h*b)[0]-reference_qr(a-h*b)[0])*probe).sum()/(2*h)
            diff=float((fd.detach()-(g*b).sum()).abs())
            assert diff<.01
        rows.append(dict(rank=k,column_noise=eps,grad=float(g.norm()),fd_error=diff))
    net=Operator('step','qr',k,42)
    z=torch.tensor([.53,-.76,.12])
    x=torch.randn(2,8,7,4096)
    with torch.no_grad():
        torch.testing.assert_close(net(x,z),net(x,torch.cat((z,net.grid.flatten())))[:,:3],atol=.0005,rtol=.0005)
write(D/'qr_tests.csv',rows)
coord=list(csv.DictReader((R/'tables/stage4_coordinate_controls.csv').open()))
assert len(coord)==144
for r in coord:
    if r['optimizer'].startswith('sgd') and r['coordinate']=='rotation':
        base=next(x for x in coord if x['coordinate']=='original' and
                  all(x[j]==r[j] for j in ('seed','epoch','optimizer')))
        assert abs(float(r['rmse'])-float(base['rmse']))<1e-10
print('Passed')
