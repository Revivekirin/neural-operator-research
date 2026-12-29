from s43_guard import guard
if __name__=="__main__": guard()
from s2_train import R,data,pod,save,torch
from models.integrated_operator import Integrated,load_head
import sys,os,time,math,json,fcntl
from torch import nn

D=R/'diagnostics/stage4_integrated'
C=R/'checkpoints/stage4_integrated'

def jobs():
    for seed in (42,43,44):
        for k in (4,2):
            for kind in ('fixed','adaptive','pod','raw'):
                yield kind,k,seed,'full'
            for kind in ('fixed','adaptive'):
                yield kind,k,seed,'held'
        for kind in ('direct','coord'):
            for split in ('full','held'):
                yield kind,0,seed,split


    for seed in (42,43,44):
        for k in (4,2):
            for kind in ('fixed','adaptive'):
                yield kind,k,seed,'coarse'
        for kind in ('direct','coord'):
            yield kind,0,seed,'coarse'


def key(*job):
    return '_'.join(map(str,job))


def observed(mask,split):
    result=mask.clone()
    if split=='held':
        result[:,[1,3,5]]=False
    return result


def supervised_error(p,y,m,mode):
    d=p-y
    if mode=='coarse':
        # Two equal-duration intervals. No within-pair XYZ detail in the loss.
        pair=(d[:,::2,:3]+d[:,1::2,:3])*.5
        d=torch.cat((pair.repeat_interleave(2,1),d[:,:,3:]),2)
        m=m.reshape(len(m),4,2).all(-1).repeat_interleave(2,1)
    return d,m


@torch.no_grad()
def measure(net,x,y,m,mode):
    net.eval()
    p=torch.cat([net(q) for q in x.split(256)])
    d,mask=supervised_error(p,y,m,mode)
    err=d[mask]
    return dict(mae=float(err.abs().mean()),rmse=float(err.square().mean().sqrt()),
                xyz_mae=float(err[:,:3].abs().mean()))


def fit(job,tr,va):
    kind,k,seed,mode=job
    name=key(*job)
    dest=C/name
    dest.mkdir(exist_ok=True)
    start=time.monotonic()
    x,_,y,m,_=tr
    v,_,t,w,_=va
    m,w=observed(m,mode),observed(w,mode)
    net=Integrated(kind,k,seed).cuda()
    if kind in ('pod','raw'):
        assert mode=='full'
        net.base.copy_(pod(y,m)[:,:k])
    epochs,lr=20,.0015
    opt=torch.optim.AdamW(net.parameters(),lr=lr,fused=True)
    g=torch.Generator(device='cuda').manual_seed(seed)
    best=float('inf')
    hist=[]
    groups=[[p for n,p in net.named_parameters() if n.startswith('enc.')==flag] for flag in (True,False)]
    for ep in range(epochs+1):
        rate=lr*(.55+.45*math.cos(math.pi*max(ep-1,0)/(epochs-1)))
        opt.param_groups[0]['lr']=rate
        stats=[]
        if ep:
            net.train()
            for j,i in enumerate(torch.randperm(len(x),generator=g,device='cuda').split(256)):
                opt.zero_grad(set_to_none=True)
                p=net(x.index_select(0,i))
                d,mask=supervised_error(p,y[i],m[i],mode)
                loss=(d.abs()*mask[:,:,None]).sum()/(7*mask.sum())
                loss.backward()
                sample=j%20==0 or j==109
                if sample:
                    old=[p.detach().clone() for p in net.parameters()]
                    norms=[torch.stack(torch._foreach_norm([p.grad for p in group])).norm() for group in groups]
                    norms.append(net.mod.weight.grad.norm() if hasattr(net,'mod') else loss.new_zeros(()))
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                if sample:
                    update=torch.stack(torch._foreach_norm(torch._foreach_sub(list(net.parameters()),old))).norm()
                    stats.append(torch.stack([loss.detach(),*norms,update]))
        rec=measure(net,v,t,w,mode)
        if stats:
            rec.update(zip(('loss','grad_enc','grad_dec','grad_adapt','update'),torch.stack(stats).mean(0).tolist()))
        assert all(math.isfinite(q) for q in rec.values())
        rec.update(epoch=ep,lr=rate,params=sum(p.numel() for p in net.parameters()))
        hist.append(rec)
        ck=dict(config=net.config,state=net.state_dict(),epoch=ep,mode=mode)
        if ep in (0,1,epochs//2,epochs):
            save(dest/f'ep{ep}.pt',ck)
        if rec['mae']<best:
            best=rec['mae']
            save(dest/'best.pt',ck)

        if ep in (1,epochs):
            print(name,ep,best,round(time.monotonic()-start,1))
    tmp=dest/'history.tmp'
    tmp.write_text(json.dumps(hist))
    tmp.replace(dest/'history.json')


if __name__=='__main__':
    tr,va=map(data,['train_nonoverlap','validation'])
    assert not tr[-1]&va[-1] and (len(tr[0]),len(va[0]))==(28012,3480)
    with (D/'targets.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        targets=dict(o=va[1].cpu(),e=va[2].cpu(),m=va[3].cpu())
        if (D/'targets0.pt').exists():
            old=torch.load(D/'targets0.pt',map_location='cpu',weights_only=True)
            assert all(torch.equal(old[k],v) for k,v in targets.items())
        else:
            save(D/'targets0.pt',targets)
    for job in jobs():
        name=key(*job)
        with (D/(name+'.lock')).open('a') as f:
            try:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (C/name/'history.json').exists():continue
            fit(job,tr,va)
