from s43_guard import guard
guard()
from s43_train import jobs,key,C,D,data,load_head,observed,supervised_error,torch
from s43_panel import R,sha256,json
from models.adaptive_operator import load_head as previous
import csv


@torch.no_grad()
def snapshot(net,name,target_epoch,source):
    results=[]
    for batch in X.split(256):
        p=net(batch)
        item={'p':p.cpu()}
        if getattr(net,'kind',None) in ('fixed','adaptive'):
            item.update(T=net.T.expand(len(p),-1,-1).cpu(),coeff=net.coeff.cpu())
            edges=torch.arange(9,dtype=torch.double,device='cuda')*.05
            err=(net.intervals(edges)-p[:,:,:3]).abs().max().item()
            assert err<1e-6
        results.append(item)
    snap={k:torch.cat([r[k] for r in results]) for k in results[0]}
    snap.update(epoch=target_epoch,source=source,hash=sha256(source.read_bytes()).hexdigest())
    snap['source']=str(source.relative_to(R))
    return snap


if __name__=='__main__':
    X,_,y,m,_=data('validation')
    root=D/'predictions'
    root.mkdir(exist_ok=True)
    for job in jobs():
        name=key(*job)
        path=C/name
        if not (path/'history.json').exists():continue
        dest=root/(name+'.pt')
        src=path/'best.pt'
        if dest.exists() and torch.load(dest,weights_only=True)['hash']==sha256(src.read_bytes()).hexdigest():continue
        hist=json.loads((path/'history.json').read_text())
        best=min(hist,key=lambda r:r['mae'])
        assert torch.load(src,map_location='cpu',weights_only=True)['epoch']==best['epoch']
        snap=snapshot(load_head(src),name,best['epoch'],src)
        err,mask=supervised_error(snap['p'].cuda(),y,observed(m,job[-1]),job[-1])
        assert abs(err[mask].abs().mean().item()-best['mae'])<1e-6
        torch.save(snap,dest)
    for r in csv.DictReader((R/'tables/stage4_adaptive.csv').open()):
        if r['encoder']!='step' or r['mode']!='B' or r['rank_group']=='8':continue
        if r['decoder'] not in ('standard','qr','pod','raw','mlp','coord','direct'):continue
        src=R/r['path']
        assert sha256(src.read_bytes()).hexdigest()==r['sha256']
        dest=root/('prior_'+r['key']+'.pt')
        if dest.exists():continue
        snap=snapshot(previous(src),r['key'],int(r['epoch']),src)
        assert abs((snap['p'].cuda()-y)[m].abs().mean().item()-float(r['mae']))<1e-6
        torch.save(snap,dest)
    print('verified',len(list(root.glob('*.pt'))))
