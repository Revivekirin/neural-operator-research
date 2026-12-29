"""Bounded expert-only interventions. Each worker loads the same split once."""
from s2_train import C, R, Head, data, torch, restore, save, pod
from torch import nn
import sys, math, csv

D = R / 'diagnostics/stage4_bottleneck'


def solve(T, y, mask, ridge=0.):
    target = torch.empty(len(y), T.size(1), 7, device=y.device, dtype=torch.float64)
    for n in range(1, 9):
        take = mask.sum(1) == n
        u,s,v = torch.linalg.svd(T[:n].double(),full_matrices=False)
        gain = s/(s.square()+ridge) if ridge else torch.where(s>s[0]*1e-13,1/s,0.)
        target[take] = ((v.T*gain)@u.T)@y[take,:n].double()
    return target


def orthogonalize(net,T):
    u,s,v = torch.linalg.svd(T.double(), full_matrices=False)
    A = s[:,None]*v
    with torch.no_grad():
        for p in net.out.parameters():
            w = p.double().reshape(len(s),7,-1)
            p.copy_(torch.einsum('ij,jkl->ikl',A,w).reshape_as(p))
    return u.float()


class Encoder(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind = kind
        self.enc = Head('step').enc
        if kind == 'gru':
            self.context = nn.GRU(128,128,batch_first=True)
        elif kind == 'chunk':
            self.context = nn.Sequential(nn.Flatten(),nn.Linear(1024,128),nn.SiLU())
        else:
            self.reduce = nn.Linear(128,16)
            if kind == 'temporal':
                self.mix = nn.Conv1d(32,32,3,padding=1,groups=32)
        torch.manual_seed(42)
        self.out = nn.Linear(128,28)

    def forward(self,x):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z = self.enc.project[:3](x)
            if self.kind == 'temporal':
                # Separate temporal filtering within each of the seven token slots.
                h = z.transpose(1,2).reshape(-1,8,32).transpose(1,2)
                z = z + self.mix(h).transpose(1,2).reshape(-1,7,8,32).transpose(1,2)
            z = self.enc.project[3:](z).float()
        if self.kind=='gru':
            z = self.context(z)[1][0]
        elif self.kind=='chunk':
            z = self.context(z)
        else:
            z = self.reduce(z).flatten(1)
        return self.out(z).reshape(-1,4,7)


def fit(kind,rank,seed,tr,va):
    torch.manual_seed(seed)
    x,_,y,m,_ = tr
    v,_,b,w,_ = va
    enc = kind in ('gru','step','chunk','temporal')
    fresh = kind.startswith('reset_')
    joint = kind in ('joint','reset_joint','reset_random')
    if enc:
        net = Encoder(kind).cuda()
        T = pod(y,m)[:,:4]
    else:
        net = restore(C/f'deep{rank}_B_{seed}/epoch20.pt')
        if fresh:
            # Copy identical, untrained encoder and coefficient readout across controls.
            torch.manual_seed(seed)
            init = Encoder('gru').cuda()
            net.enc.project.load_state_dict(init.enc.project.state_dict())
            net.enc.context.load_state_dict(init.context.state_dict())
            net.out.load_state_dict(init.out.state_dict())
            if kind=='reset_random':
                net.trunk.load_state_dict(restore(C/f'deep{rank}_B_{seed}/epoch0.pt').trunk.state_dict())
        net.trunk.requires_grad_(joint)
        T = net.trunk(net.tau).detach()
    def predict(q):
        if enc:
            c = net(q)
            return T@c,c
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z = net.enc.project(q)
        c = net.out(net.enc.context(z.float())[1][0]).reshape(-1,rank,7)
        return (net.trunk(net.tau) if joint else T)@c,c

    @torch.no_grad()
    def evaluate():
        net.eval()
        return [torch.cat(z) for z in zip(*(predict(q) for q in v.split(256)))]

    equiv = 0.
    if kind.startswith('orth') or kind=='reset_orth':
        before = evaluate()[0]
        T = orthogonalize(net,T)
        equiv = (evaluate()[0]-before).abs().max().item()
        assert equiv < 1e-5
    ridge = .01**2 * float(torch.linalg.matrix_norm(T,2))**2 if kind=='ridge' else 0.
    coeff = kind in ('oracle','ridge','orth_coeff')
    if coeff:
        labels = solve(T,y,m,ridge).float()
        assert torch.isfinite(labels).all()
    params = [p for p in net.parameters() if p.requires_grad]
    lr = .0015 if enc or fresh else .00045
    opt = torch.optim.AdamW(params,lr=lr,fused=True)
    epochs = 20 if enc or fresh else 6
    g = torch.Generator(device='cuda').manual_seed(seed+100)
    key = f'{kind}_{rank}_{seed}'
    rows = []
    for ep in range(epochs+1):
        rate = lr*(.55+.45*math.cos(math.pi*max(0,ep-1)/(epochs-1)))
        opt.param_groups[0]['lr'] = rate
        if ep:
            net.train()
            losses = []
            for i in torch.randperm(len(x),device='cuda',generator=g).split(256):
                opt.zero_grad(set_to_none=True)
                p,c = predict(x.index_select(0,i))
                if coeff:
                    loss = (c-labels[i]).square().mean()
                else:
                    d = (p-y[i]).abs()
                    if kind in ('mse','orth_mse'):
                        d = d.square()
                    loss = (d*m[i,:,None]).sum()/(7*m[i].sum())
                loss.backward()
                gn = nn.utils.clip_grad_norm_(params,1.)
                opt.step()
                losses.append(torch.stack([loss.detach(),gn]))
            lossval,grad = torch.stack(losses).mean(0).tolist()
            assert math.isfinite(lossval+grad)
        p,c = evaluate()
        basis = net.trunk(net.tau).detach() if joint else T
        oracle = solve(basis,b,w)
        target = solve(basis,b,w,ridge) if ridge else oracle
        d = (p-b)[w].double()
        def rms(q):
            return q.square().mean().sqrt().item()
        rows.append(dict(experiment='encoder' if enc else ('reset' if fresh else 'branch'),variant=kind,rank=rank,seed=seed,
            epoch=ep,updates=ep*110,trainable=sum(t.numel() for t in params),lr=rate,
            train_loss=lossval if ep else '',grad=grad if ep else '',mae=d.abs().mean().item(),rmse=rms(d),
            oracle_rmse=rms((basis.double()@oracle-b)[w]),coeff_rmse=rms(c-oracle),
            target_coeff_rmse=rms(c-target),coeff_rms=rms(c),oracle_coeff_rms=rms(oracle),
            condition=torch.linalg.cond(basis.double()).item(),ridge=ridge,equiv_max=equiv))
    assert all(math.isfinite(r['rmse']) for r in rows)
    save(D/(key+'.pt'),dict(state=net.state_dict(),basis=basis,variant=kind,seed=seed,rank=rank))
    with (D/(key+'.csv')).open('w',newline='') as f:
        out = csv.DictWriter(f,fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)
    print(key,rows[0]['rmse'],rows[-1]['rmse'],equiv)


if __name__=='__main__':
    worker = int(sys.argv[1])
    tr,va = map(data,['train_nonoverlap','validation'])
    assert not tr[-1]&va[-1] and (len(tr[0]),len(va[0]))==(28012,3480)
    jobs = [(k,4,42) for k in ('gru','step','chunk','temporal')]
    jobs += [(k,r,s) for r,s in [(4,42),(8,42),(4,43)] for k in
             ('l1','oracle','ridge','orth_coeff','mse','orth_mse','joint','orth_l1')]
    controls = [(k,4,42) for k in ('reset_fixed','reset_orth','reset_joint','reset_random')]
    jobs = controls if '--controls' in sys.argv else jobs+controls
    for job in jobs[worker::4]:
        fit(*job,tr,va)
