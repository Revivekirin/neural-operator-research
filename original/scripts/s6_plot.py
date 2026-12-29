"""Prespecified seed 42 contrasts, with pilot and independent panels kept apart."""
from s6_summary import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

rows=read(tables/'stage6_contrasts.csv')
comparisons=[
 ('H1','step_qr_4_42_B','Step QR vs standard'),
 ('H1','token_qr_4_42_B','Token QR vs standard'),
 ('H2','step_qr_4_42_B','Step QR vs POD'),
 ('H2','token_qr_4_42_B','Token QR vs POD'),
 ('H3','step_conditioned_4_42_B','Adaptive basis vs step QR'),
 ('warp_vs_identity','step_warp_4_42_B','Time warp vs identity'),
 ('adaptive_direct','step_conditioned_4_42_B','Adaptive basis vs step direct'),
 ('H6','step_qr_4_42_B','Step QR vs per-step MLP'),
 ('H6','token_qr_4_42_B','Token QR vs per-step MLP'),
 ('H6','step_integrated_adaptive_4_42_B','Integrated vs per-step MLP')]
fig,axes=plt.subplots(1,2,figsize=(12,6.1),sharey=True,layout='constrained')
for ax,panel,col,title in zip(axes,('pilot','confirm'),('#08665c','#31428e'),('Exploratory · 38 scenes','Independent · 40 scenes')):
    ax.axvline(0,color='#8c9195',lw=1,ls='--')
    for i,(h,k,label) in enumerate(comparisons):
        r=next(r for r in rows if r['panel']==panel and r['hypothesis']==h and r['left']==k and r['interval']=='8')
        v,lo,hi=[100*float(r[j]) for j in ('estimate','lo','hi')]
        ax.plot([lo,hi],[i,i],color=col,lw=2)
        ax.scatter([v],[i],s=48,color=col,zorder=3)
        ax.text(1.01,i,f"{r['wins']} / {r['losses']}",transform=ax.get_yaxis_transform(),va='center',fontsize=9)
    ax.set_title(title,loc='left',fontweight='bold')
    ax.set_yticks(range(len(comparisons)),[j[-1] for j in comparisons])
    ax.set_ylim(len(comparisons)-.45,-.55)
    ax.grid(axis='y',alpha=.18)
    ax.set_xlabel('Paired success difference (percentage points)')
    ax.spines[['right','top','left']].set_visible(False)
    ax.tick_params(axis='y',length=0)
limit=max(20,max(abs(q) for ax in axes for q in ax.get_xlim()))
for ax in axes:ax.set_xlim(-limit,limit)
fig.suptitle('Expert B · seed 42     |     95% scene bootstrap intervals     |     counts show wins / losses',fontsize=12)
fig.savefig(D/'paired.png',dpi=155)
