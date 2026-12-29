import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from s43_analysis import read
from s43_metrics import D,R,write,np
from collections import defaultdict


def transfer():
    results=read(D/'transfer.csv')
    lifts=read(D/'discrete_lift.csv')
    names=['fixed_4','adaptive_4','direct_0','coord_0','fixed_2','adaptive_2']
    labels=['Fixed 4','Adaptive 4','Direct','Coordinate','Fixed 2','Adaptive 2']
    palette=['#167969','#eb8742','#475999','#913f5d']
    fig,axes=plt.subplots(2,1,figsize=(10,7.3),layout='constrained')
    pairs=[]
    for ax,(exp,title,methods) in zip(axes,[
        ('held','Withheld native slots 1, 3, 5',['model','linear','natural_cubic']),
        ('4to8','Four interval totals to eight native commands',['model','linear','natural_cubic','lift'])]):
        x=np.arange(len(names))
        for j,method in enumerate(methods):
            scores=[]
            for name in names:
                if method=='lift':
                    vals={r['key']:float(r['rmse_mm']) for r in lifts if r['k']=='4' and r['key'].startswith(name+'_')}
                else:
                    vals={r['key']:float(r['rmse_mm']) for r in results if r['experiment']==exp and
                          r['key'].startswith(name+'_') and r['method']==method}
                assert len(vals)==3
                scores.append(list(vals.values()))
                if method!='model':
                    for k,v in vals.items():
                        base=next(float(r['rmse_mm']) for r in results if r['key']==k and r['method']=='model')
                        pairs.append(dict(key=k,experiment=exp,baseline=method,model_minus_baseline_mm=base-v))
            mean=np.mean(scores,axis=1)
            ix=x+(j-(len(methods)-1)/2)*.19
            ax.bar(ix,mean,width=.175,color=palette[j],label=['Head output','Linear','Natural cubic','DCT lift'][j])
            for xx,yy in zip(ix,scores):
                ax.scatter([xx]*3,yy,facecolor='white',edgecolor=palette[j],lw=.9,s=13,zorder=4)
        ax.set_yscale('log')
        ax.set_xticks(x,labels)
        ticks=[1,1.5,2,3,5,10,20] if exp=='held' else [1,1.5,2,3,5,8]
        ax.set_yticks(ticks,[str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_ylim(1,32 if exp=='held' else 12)
        ax.set_ylabel('XYZ RMSE (mm, log scale)')
        ax.grid(axis='y',alpha=.22)
        ax.legend(ncol=len(methods),fontsize=9,loc='upper right')
        ax.set_title(title,loc='left',weight='bold')
    fig.suptitle('Validation commands · three-seed means and individual runs')
    fig.savefig(D/'transfer.png',dpi=160)
    write(D/'paired_transfer.csv',pairs)


def execution():
    table=read(R/'tables/stage4_integrated_rollouts.csv')
    rows=read(D/'episodes.csv')
    cols=['#304b80','#00836e','#da772b']
    fig,axes=plt.subplots(1,3,figsize=(12,4.5),layout='constrained')
    for ax,rec,color in zip(axes,[r for r in table if r['model']=='adaptive_4'],cols):
        selected=[r for r in rows if all(r[k]==rec[k] for k in ['model','hz','stride'])]
        p=[]; t=[]
        for r in selected:
            with np.load(R/r['path']) as z:
                p.extend(np.linalg.norm(z['target_delta'],axis=1)*1000)
                t.extend(np.linalg.norm(np.diff(z['tcp'],axis=0),axis=1)*1000)
        ax.scatter(p,t,s=5,color=color,alpha=.23,edgecolors='none')
        ax.plot([0,90],[0,90],ls='--',lw=1,color='.45')
        ax.set(xlim=(-2,90),ylim=(-2,max(90,max(t)+1)),xlabel='OSC target norm (mm)',
               title=f"{rec['hz']} Hz · replan every {float(rec['replan_s']):.1f} s\n{rec['success']}/20 successes")
    axes[0].set_ylabel('Measured TCP step norm (mm)')
    fig.suptitle('Adaptive rank 4 · all executed nominal steps')
    fig.savefig(D/'execution.png',dpi=150)


if __name__=='__main__':
    transfer()
    if (R/'tables/stage4_integrated_rollouts.csv').exists():execution()
