from s6c_stats import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
import textwrap
F=R/'figures/stage6c/task_heatmaps'
F.mkdir(parents=True,exist_ok=True)
short=['OFT','MLP','Direct','POD','QR','Adaptive','Standard','Integrated']
ids=list(labels)
ticks=[dict(libero_10='Long',libero_goal='Goal',libero_object='Object',libero_spatial='Spatial')[s]+f' {b:02}' for s,b in ids]
cats=['Robot','Layout','Camera','Noise','Language','Texture','Light']
colors=['#263653','#198381','#ba650b','#715cac','#b8405a','#0069af','#428b36','#682a45']
def heat(name,title,columns,values,div=False):
 fig,ax=plt.subplots(figsize=(11,16),layout='constrained')
 mat=np.full((40,len(columns)),np.nan)
 for (i,j),(v,n) in values.items():mat[i,j]=v/n
 ax.set_facecolor('#eef1f5')
 cmap='RdBu' if div else 'YlGnBu'
 img=ax.imshow(mat,aspect='auto',vmin=-1 if div else 0,vmax=1,cmap=cmap)
 ax.set_yticks(range(40),ticks);ax.set_xticks(range(len(columns)),columns)
 ax.tick_params(length=0,labeltop=True,top=True,labelbottom=False)
 for i in range(40):
    if i%10==0:ax.axhline(i-.5,color='white',lw=3)
    for j in range(len(columns)):
        c=mat[i,j]
        label='N/A'
        if np.isfinite(c):
            v,n=values[i,j]
            label=(f'{100*c:+.0f} ({v:+d}/{n})' if div else f'{100*c:.0f}% ({v}/{n})')
        ax.text(j,i,label,ha='center',va='center',fontsize=8,color='white' if abs(c)>.55 else '#1b2539')
 ax.set_title(title+'\n'+('Percentage points (net wins / paired scenes)' if div else 'Success rate (successes / evaluated scenes)'),loc='left',pad=28,fontweight='bold')
 fig.savefig(F/(name+'.png'),dpi=140)
 pdf.savefig(fig);plt.close(fig)
def main():
 global pdf
 data=pd.read_csv(D/'episodes.csv')
 tasks=pd.read_csv(T/'stage6c_task_mechanism.csv')
 keys=models+([plan['controls'][1]] if plan['controls'][1] in set(data.model) else [])
 with PdfPages(F/'atlas.pdf') as pdf:
    for panel in ['nominal','ood']:
        q=tasks[(tasks.panel==panel)&tasks.model.isin(keys)]
        v={(ids.index((r.suite,r.base)),keys.index(r.model)):(r.success,r.n) for r in q.itertuples()}
        heat(panel,panel.upper()+'   /   Task results',short[:len(keys)],v)
        fig,axs=plt.subplots(1,len(keys),figsize=(17,15),sharey=True,layout='constrained')
        for j,(k,ax) in enumerate(zip(keys,axs)):
            for r in q[q.model==k].itertuples():
                i=ids.index((r.suite,r.base))
                ax.plot([r.lo,r.hi],[i,i],lw=1.2,color=colors[j]);ax.scatter(r.rate,i,s=13,color=colors[j]);ax.text(1.07,i,f'{r.success}/{r.n}',fontsize=7,va='center')
            ax.set(xlim=(-.05,1.5),ylim=(39.5,-.5),xticks=[0,.5,1],yticks=range(40),yticklabels=ticks,title=short[j]);ax.grid(alpha=.14)
        fig.suptitle(panel.upper()+'   /   Observed success and exact 95% binomial intervals · blank rows have no data')
        pdf.savefig(fig);fig.savefig(F/(panel+'_intervals.png'),dpi=130);plt.close(fig)
    x=data[data.panel=='ood']
    pairs=[(k,None) for k in keys]+[(adapt,original),(adapt,pod),(qr,standard)]
    for a,b in pairs:
        z=x[x.model==a]
        if b:
            z=z.merge(x[x.model==b][['key','success']],on='key',suffixes=('','_ref'))
            z['success']=z.success-z.success_ref
        v={(ids.index((s,t)),plan['categories'].index(c)):(int(f.success.sum()),len(f)) for (s,t,c),f in z.groupby(['suite','base','category'])}
        label=short[keys.index(a)]+(' minus '+short[keys.index(b)] if b else '')
        heat(label.replace(' ','_'),label+'   /   LIBERO-Plus',cats,v,bool(b))
    for panel in ['nominal','ood']:
        fig,axs=plt.subplots(2,4,figsize=(17,8),layout='constrained')
        for j,ax in enumerate(axs.flat):
            if j>=len(keys):ax.axis('off');continue
            q=tasks[(tasks.panel==panel)&(tasks.model==keys[j])]
            ax.scatter(q.task_mae,q.rate,c=colors[j],s=24,alpha=.7)
            for r in q.itertuples():ax.annotate(f'{r.success}/{r.n}',(r.task_mae,r.rate),xytext=(2,3),textcoords='offset points',fontsize=5)
            ax.set(title=short[j],xlabel='Expert validation MAE',ylabel='Task success',ylim=(-.08,1.13));ax.grid(alpha=.15)
        fig.suptitle(panel.upper()+'   /   Offline error vs closed-loop success · each point is one task')
        pdf.savefig(fig);fig.savefig(F/(panel+'_scatter.png'),dpi=150);plt.close(fig)
if __name__=='__main__':main()
