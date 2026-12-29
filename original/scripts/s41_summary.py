from s41_panel import R,C,sha
from s41_audit import D,A,write
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


curves=[]
directions=[]
for p in sorted(C.glob('*/history.json')):
    name=p.parent.name
    curves.extend(read(A/(name+'.csv')))
    directions.extend(read(A/(name+'_dirs.csv')))
results=[r for r in curves if r['selected']=='1']
assert len(results)==123
lookup={r['key']:r for r in results}
for r in read(D/'reload.csv'):
    assert lookup[r['key']]['sha256']==r['sha256']
assert len(read(D/'reload.csv'))==len(results)
write(D/'curves.csv',curves)
write(D/'directions.csv',directions)
write(R/'tables/stage4_conditioned.csv',results)
write(D/'stage6b.csv',[r for r in results if r['mode'] in ('B','C') and
                        r['encoder'] in ('token','step','gru','chunk') and
                        r['decoder'] in ('qr','standard','direct','pod') and '_4_' in r['key']])


def vals(enc,dec,mode='B',metric='mae'):
    return np.array([float(lookup[f'{enc}_{dec}_4_{s}_{mode}'][metric]) for s in (42,43,44)])


encs=['gru','step','chunk','token']
decs=['direct','pod','standard','qr']
summary=[]
pairs=[]
for mode in 'BC':
    for enc in encs if mode=='B' else ['step','token']:
        for dec in decs:
            row=dict(mode=mode,encoder=enc,decoder=dec,n=3)
            for metric in ('mae','rmse','oracle_rmse','in_span_rmse','condition','effective_rank'):
                v=vals(enc,dec,mode,metric)
                row[metric]=v.mean()
                row[metric+'_sd']=v.std(ddof=1)
            summary.append(row)
            for metric in ('mae','rmse'):
                diff=vals(enc,dec,mode,metric)-vals(enc,'standard',mode,metric)
                step=vals('step',dec,mode,metric)-vals('step','standard',mode,metric)
                for seed,d,b in zip((42,43,44),diff,step):
                    pairs.append(dict(mode=mode,encoder=enc,decoder=dec,metric=metric,seed=seed,
                        minus_standard=d,interaction_vs_step=d-b))
write(R/'tables/stage4_encoder_decoder.csv',summary)
write(D/'paired.csv',pairs)
fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
for ax,enc in zip(axes.flat,encs):
    for dec in decs:
        ys=np.array([[float(r['mae']) for r in curves if r['key']==f'{enc}_{dec}_4_{s}_B'][1:]
                      for s in (42,43,44)])
        x=np.arange(1,21)
        ax.plot(x,ys.mean(0),label=dec)
        ax.fill_between(x,ys.min(0),ys.max(0),alpha=.12)
    ax.set(title=enc,xlabel='Epoch',ylabel='Validation MAE',ylim=(.018,.12),xticks=[1,5,10,15,20])
    ax.grid(alpha=.2)
axes.flat[0].legend(ncol=2,fontsize=8)
fig.suptitle('Expert supervision · mean and range over three seeds')
fig.savefig(D/'learning.png',dpi=155)
