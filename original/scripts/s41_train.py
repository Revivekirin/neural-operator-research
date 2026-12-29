from s2_train import R,data,pod,save,torch
from models.conditioned_operator import Operator,load_head
import sys,os,time,math,json,fcntl
from torch import nn

D=R/'diagnostics/stage4_conditioned'
C=R/'checkpoints/stage4_conditioned'
encoders=('step','token','gru','chunk')
decoders=('standard','qr','pod','direct')


def jobs():
    for seed in (42,43,44):
        for dec in decoders:
            for enc in encoders:
                yield enc,dec,4,seed,'B'
        for enc in ('step','token'):
            for dec in decoders:
                for mode in 'AC':
                    yield enc,dec,4,seed,mode
    for seed in (42,43,44):
        for dec in ('norm','reg','tuned','hybrid'):
            yield 'token',dec,4,seed,'B'
        for enc in ('pool','attn','aware'):
            yield enc,'qr',4,seed,'B'
    for enc in ('step','token'):
        for dec in ('standard','qr','pod'):
            yield enc,dec,8,42,'B'


def key(enc,dec,k,seed,mode):
    return f'{enc}_{dec}_{k}_{seed}_{mode}'


@torch.no_grad()
def measure(net,x,y,m):
    net.eval()
    ps,cs=[],[]
    for q in x.split(256):
        ps.append(net(q))
        cs.append(net.coeff)
    p,c=torch.cat(ps),torch.cat(cs)
    err=(p-y)[m]
    return dict(mae=err.abs().mean().item(),rmse=err.square().mean().sqrt().item(),
                repair=getattr(net,'repair',torch.tensor(0.)).item()),dict(T=net.T.cpu(),coeff=c.cpu())


def fit(job,tr,va):
    enc,dec,k,seed,mode=job
    name=key(*job)
    dest=C/name
    dest.mkdir(exist_ok=True)
    start=time.monotonic()
    x,a,b,m,_=tr
    v,o,e,w,_=va
    y,t=(a,o) if mode=='A' else (b,e)
    net=Operator(enc,dec,k,seed).cuda()
    if mode=='C':
        net=load_head(C/key(*job[:-1],'A')/'best.pt')
    elif dec in ('pod','hybrid','tuned'):
        net.fixed.copy_(pod(y,m)[:,:k])
    epochs,lr=(10,.00045) if mode=='C' else (20,.0015)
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
                mask=m[i,:,None]
                loss=((p-y[i]).abs()*mask).sum()/(7*mask.sum())
                if dec=='reg':
                    loss=loss+.01*(net.T.T@net.T-torch.eye(k,device='cuda')).square().mean()
                loss.backward()
                sample=j%20==0 or j==109
                if sample:
                    old=[p.detach().clone() for p in net.parameters()]
                    norms=[torch.stack(torch._foreach_norm([p.grad for p in group])).norm() for group in groups]
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                if sample:
                    update=torch.stack(torch._foreach_norm(torch._foreach_sub(list(net.parameters()),old))).norm()
                    stats.append(torch.stack([loss.detach(),*norms,update]))
        rec,arrays=measure(net,v,t,w)
        if stats:
            rec.update(zip(('loss','grad_enc','grad_dec','update'),torch.stack(stats).mean(0).tolist()))
        assert all(math.isfinite(q) for q in rec.values())
        rec.update(epoch=ep,lr=rate,params=sum(p.numel() for p in net.parameters()))
        hist.append(rec)
        ck=dict(config=net.config,state=net.state_dict(),epoch=ep,mode=mode)
        if ep in (0,1,epochs//2,epochs):
            save(dest/f'ep{ep}.pt',ck)
        if rec['mae']<best:
            best=rec['mae']
            save(dest/'best.pt',ck)
        save(dest/f'dyn{ep}.pt',arrays)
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
            if job[-1]=='C' and not (C/key(*job[:-1],'A')/'history.json').exists():continue
            fit(job,tr,va)
            if job[-1]=='A':
                child=(*job[:-1],'C')
                # The parent worker also claims C if no other worker has started it.
                with (D/(key(*child)+'.lock')).open('a') as ch:
                    fcntl.flock(ch,fcntl.LOCK_EX)
                    if not (C/key(*child)/'history.json').exists():fit(child,tr,va)
