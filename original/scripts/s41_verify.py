from s41_train import C,D,R,jobs,key,data,measure,load_head,torch
from s41_audit import write
from s41_panel import sha
from models.s2 import restore
import csv,json


@torch.no_grad()
def main():
    x,o,e,m,_=data('validation')
    refs=[]
    hashes={r['key']:r for r in csv.DictReader((R/'tables/stage2b_checkpoints.csv').open())}
    for k in ['original','step_B_42','step_C_42','gru_B_42']:
        if k=='original':
            pred=o
        else:
            path=R/hashes[k]['path']
            assert sha(path)==hashes[k]['sha256']
            model=restore(path)
            pred=torch.cat([model(q) for q in x.split(256)])
        d=(pred-e)[m]
        refs.append(dict(key=k,mae=float(d.abs().mean()),rmse=float(d.square().mean().sqrt())))
    write(D/'references.csv',refs)
    rows=[]
    for job in jobs():
        name=key(*job)
        dest=C/name
        path=dest/'best.pt'
        net=load_head(path)
        y=o if job[-1]=='A' else e
        rec,arrays=measure(net,x,y,m)
        hist=json.loads((dest/'history.json').read_text())
        best=min(hist,key=lambda r:r['mae'])
        assert abs(rec['mae']-best['mae'])<1e-6 and abs(rec['rmse']-best['rmse'])<1e-6
        T=arrays['T'].cuda()
        q=torch.tensor([-.85,-.1,.2,.75],device='cuda')
        t=torch.cat((net.grid.flatten(),q))
        Z=net.basis(t)
        grid=(T-Z[:8]).abs().max().item()
        subset=(Z[8:]-net.basis(q)).abs().max().item()
        assert grid<.002 and subset<.002,(name,grid,subset)
        rows.append(dict(key=name,sha256=sha(path),epoch=best['epoch'],mae=rec['mae'],
                         rmse=rec['rmse'],grid_error=grid,subset_error=subset))
    write(D/'reload.csv',rows)
    print('Reloaded',len(rows))


if __name__=='__main__':
    main()
