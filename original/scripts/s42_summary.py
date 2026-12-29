from s42_common import *
from s42_oracle import mse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

torch.set_num_threads(1)


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


data=load(D/'targets0.pt')
valid=data['m'].all(1)
reloads={r['key']:r for r in read(D/'reload.csv')}
assert len(reloads)==122,len(reloads)
results,curves,geometry,oracle=[],[],[],[]
for path in paths():
    key=path.name
    enc,dec,k,seed,mode=key.split('_')
    hist,i=history(path)
    G=read(D/'geometry'/(key+'.csv'))
    geometry.extend(G)
    best=next(r for r in G if r['selected']=='1')
    assert int(best['epoch'])==i
    curves.extend(dict(key=key,**r) for r in hist)
    assert sha(path/'best.pt')==reloads[key]['sha256']
    results.append(dict(key=key,encoder=enc,decoder=dec,rank_group=k,seed=seed,mode=mode,
        source='4-2' if path.parent==C else '4-1',epoch=i,params=hist[i]['params'],
        mae=hist[i]['mae'],rmse=hist[i]['rmse'],oracle_rmse=best.get('oracle_rmse',''),
        in_span_rmse=best.get('in_span_rmse',''),path=str((path/'best.pt').relative_to(R)),
        sha256=reloads[key]['sha256']))
    if dec in ('mlp','coord','direct'): continue
    y=data['o' if mode=='A' else 'e'][valid].double()
    z=load(path/f'dyn{i}.pt')
    T,w,d=frame(dec,z)
    if T.ndim==3: T=T[valid]
    pred=T@z['coeff'][valid].double()
    def size(w,d,ids):
        if w is not None: return float(w[ids].abs().amax(1).mean())
        if d is not None: return float(torch.linalg.matrix_norm(d[ids]).mean())
        return ''
    loss=mse(T,y)
    record=dict(key=key,complete=len(y),actual=float((pred-y).square().mean().sqrt()),
        predicted_basis_oracle=float(loss.mean().sqrt()),predicted_magnitude=size(w,d,valid),
        full_mask_oracle=best['oracle_rmse'],shuffled_oracle=best.get('shuffled_oracle_rmse',''),
        reference_oracle=best.get('reference_oracle_rmse',''))
    if dec in ('warp','raw','conditioned') and k!='8' and mode!='A':
        opt=load(D/'oracle'/(key+'.pt'))
        assert opt['checkpoint']==reloads[key]['sha256']
        U,w,d=frame(dec,dict(base=z['base'],z=opt['q']))
        optimized=mse(U,y)
        assert float((optimized-loss).max())<1e-6
        record.update(target_optimized_oracle=float(optimized.mean().sqrt()),
                      target_optimized_magnitude=size(w,d,slice(None)))
    oracle.append(record)
write(TAB/'stage4_adaptive.csv',results)
write(TAB/'stage4_adaptive_geometry.csv',geometry)
write(TAB/'stage4_adaptive_oracle.csv',oracle)
write(D/'curves.csv',curves)
write(D/'stage6b.csv',[r for r in results if r['mode']!='A' and r['rank_group']!='8'])
rmap={r['key']:r for r in results}
pairs=[]
for r in results:
    if r['decoder'] not in ('conditioned','raw','warp') or r['mode']=='A' or r['rank_group']=='8':continue
    for control in ('pod','qr','identity','direct','raw'):
        c=rmap.get(r['key'].replace('_'+r['decoder']+'_','_'+control+'_'))
        if not c or c==r: continue
        pairs.append(dict(key=r['key'],control=control,**{k:r[k]-c[k] for k in ('mae','rmse')},
            **{k:float(r[k])-float(c[k]) if c[k] else '' for k in ('oracle_rmse','in_span_rmse')}))
write(D/'paired.csv',pairs)
fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
for j,k in enumerate([2,4]):
    for dec in ('pod','qr','warp','raw','conditioned'):
        names=[f'step_{dec}_{k}_{s}_B' for s in (42,43,44)]
        series=np.array([[r['mae'] for r in curves if r['key']==n][1:] for n in names])
        axes[0,j].plot(range(1,21),series.mean(0),label=dec)
        axes[1,j].plot([0,1,10,20],[np.mean([float(r['oracle_rmse']) for r in geometry if
            r['key'] in names and int(r['epoch'])==i]) for i in [0,1,10,20]],'o-',label=dec)
    axes[0,j].set_title(f'Local rank {k}')
    for i in (0,1):
        axes[i,j].set(xlabel='Epoch',ylabel=['Validation MAE','Oracle RMSE'][i],xticks=[1,5,10,15,20])
        axes[i,j].grid(alpha=.2)
axes[0,0].legend(fontsize=8,ncol=2)
fig.suptitle('Per-step encoder · Expert B · three-seed means')
fig.savefig(D/'curves.png',dpi=150)
print(len(results),len(geometry),len(oracle),len(curves))
