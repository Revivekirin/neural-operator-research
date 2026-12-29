"""Reload every intervention. For folded models the saved basis overrides the old trunk."""
from s4_train import D, R, Head, Encoder, data, torch, solve
from s4_audit import write
import csv


@torch.no_grad()
def check():
    x,_,y,m,_ = data('validation')
    rows, curves, strata = [],[],[]
    for path in sorted(D.glob('*.pt')):
        ck = torch.load(path,weights_only=True,map_location='cuda')
        kind,k = ck['variant'],ck['rank']
        T = ck['basis']
        with path.with_suffix('.csv').open() as f:
            history = list(csv.DictReader(f))
        end = history[-1]
        assert len(history)==(7 if end['experiment']=='branch' else 21)
        curves.extend(history)
        rows.append(end)
        enc = end['experiment']=='encoder'
        model = (Encoder(kind) if enc else Head(f'deep{k}')).cuda()
        model.load_state_dict(ck['state'])
        model.eval()
        pieces=[]
        for q in x.split(256):
            result=model(q)
            pieces.append(result if enc else model.coeff)
        c=torch.cat(pieces)
        e=T@c-y
        assert abs(float(e[m].double().square().mean().sqrt())-float(end['rmse']))<1e-7
        if kind.startswith('orth') or kind=='reset_orth':
            assert abs(float(end['condition'])-1)<1e-5
        target=solve(T,y,m,float(end['ridge']))
        for group,ids in [('complete',m.all(1)),('partial',~m.all(1))]:
            d=e[ids][m[ids]].double()
            strata.append(dict(key=path.stem,group=group,n=int(ids.sum()),
                target_rms=float(target[ids].square().mean().sqrt()),
                coeff_rmse=float((c[ids]-target[ids]).square().mean().sqrt()),
                action_rmse=float(d.square().mean().sqrt()),mae=float(d.abs().mean())))
    assert len(rows)==32
    write(D/'prefix.csv',strata)
    write(D/'trajectories.csv',curves)
    write(R/'tables/stage4_bottleneck.csv',rows)
    print('verified',len(rows),len(curves))


if __name__=='__main__':
    check()
