import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D = Path(__file__).resolve().parents[1]/'diagnostics/stage4_bottleneck'


def read(name):
    with (D/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def line(ax, rows, field, label):
    ax.plot([int(r['epoch']) for r in rows], [float(r[field]) for r in rows],label=label)


fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
a,b,c,d=axes.flat
history=[r for r in read('audit') if r['scope']=='snapshot' and r['key']=='deep4_B_42']
for j in range(4):
    a.plot([float(r['spectrum'].split()[j]) for r in history],label=f'σ{j+1}')
a.set(title='Learned spectrum · Stage 2-B',ylabel='Singular value',yscale='log')
for k in ['reset_fixed','reset_joint','reset_orth','gru']:
    line(b,read(k+'_4_42'),'rmse',{'gru':'POD 4','reset_fixed':'Frozen','reset_joint':'Joint','reset_orth':'Orthogonal'}[k])
b.set(title='Fresh GRU branch · masked L1',ylabel='Validation RMSE',yscale='log')
for k in ['l1','oracle','ridge','orth_coeff','orth_mse']:
    rows=read(k+'_4_42')
    line(c,rows,'rmse',k)
    start=float(rows[0]['target_coeff_rmse'])
    d.plot([float(r['target_coeff_rmse'])/start for r in rows],label=k)
c.set(title='Continued training · actions',ylabel='Validation RMSE',yscale='log')
d.set(title='Continued training · coefficients',ylabel='Target RMSE / initial target RMSE')
for ax in axes.flat:
    ax.set_xlabel('Epoch')
    ax.legend(fontsize=8,ncol=2)
    ax.grid(alpha=.2)
fig.suptitle('Expert supervision  ·  Rank 4  ·  Seed 42')
fig.savefig(D/'learning.png',dpi=150)
