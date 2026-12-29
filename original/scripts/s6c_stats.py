from s6c_registry import *
import pandas as pd,numpy as np,itertools
from scipy.stats import binomtest,spearmanr,beta
from functools import lru_cache
T=R/'tables'
models=plan['primary']; original,mlp,direct,pod,qr,adapt,standard=models
refs=[original,direct,pod]
labels={(q['suite'],q['base']):q['instruction'] for q in plan['nominal']}
tags=['panel','model','suite','base']
def put(d,name):
 path=T/('stage6c_'+name+'.csv');t=path.with_suffix('.tmp')
 d.to_csv(t,index=False);t.replace(path)
@lru_cache(None)
def test(w,l):
 return binomtest(w,w+l).pvalue if w+l else 1.
def holm(d):
 order=np.argsort(d.p.to_numpy())
 y=np.minimum(1,np.maximum.accumulate(d.p.to_numpy()[order]*np.arange(len(d),0,-1)))
 return y[np.argsort(order)]
def stats(x):
 n=len(x);m=x.mean()
 return dict(n=n,rate=m,success=int(x.sum()))
def ci(d):
 a=d.success;b=d.n-a
 d['lo']=np.where(a==0,0,beta.ppf(.025,a,b+1))
 d['hi']=np.where(b==0,1,beta.ppf(.975,a+1,b))
 return d
def grouped(df,cols):
 d=df.groupby(cols).agg(n=('success','size'),success=('success','sum'),rate=('success','mean'),
  duration_s=('duration_s','mean'),replans=('queries','mean'),tcp_m=('tcp_m','mean'),gripper_events=('events','sum'),
  contact_steps=('contact_steps','sum'),contact_onsets=('contact_onsets','sum'),grasp_onsets=('grasp_onsets','sum'),
  variation=('variation','mean'),first_grip=('first_grip','mean'),stagnation=('stagnant','mean'),recovery=('resumed','mean'),
  regrasp=('regrasp','mean'),horizon=('horizon','mean'),phases=('phase',lambda v:json.dumps(v.value_counts().to_dict())),
  **{f'{name}_{ref}':(f'{name}_{ref}','sum') for ref in refs for name in ['matched','wins','losses']}).reset_index()
 for ref in refs:
    d.loc[d['matched_'+ref]==0,['wins_'+ref,'losses_'+ref]]=np.nan
 d['instruction']=[labels[s,b] for s,b in zip(d.suite,d.base)]
 return ci(d)
def identity(d):
 d['seed']=d.model.map({k:h['seed'] for k,h in registry().items()})
 d['protocol']=d.model.map({k:h['protocol'] for k,h in registry().items()})
 return d
def main():
 df=pd.read_csv(D/'episodes.csv')
 idx=df.pivot(index='key',columns='model',values='success').reindex(columns=registry())
 for ref in refs:
    x=df.success-df.key.map(idx[ref])
    for name,y in zip(['matched','wins','losses'],[x.notna(),x>0,x<0]):df[name+'_'+ref]=y
 inventory=pd.DataFrame(plan['inventory'])
 put(inventory,'inventory')
 tasks=identity(grouped(df,tags));put(tasks,'task_results')
 g=grouped(df,tags+['category'])
 base=pd.DataFrame(plan['nominal']+plan['ood']).groupby(['panel','suite','base','category']).size().reset_index(name='planned')
 grid=base.merge(pd.DataFrame(dict(model=list(dict.fromkeys(models+list(df.model.unique()))))),how='cross')
 g=identity(grid.merge(g,how='left'))
 g['instruction']=[labels[s,b] for s,b in zip(g.suite,g.base)]
 put(g,'task_perturbation')
 offline=pd.read_csv(D/'offline.csv')
 geometry=pd.read_csv(T/'stage4_adaptive_geometry.csv')
 geometry=geometry[geometry.selected==1].set_index('key')
 cond=pd.read_csv(T/'stage4_conditioned.csv').set_index('key')
 geom=geometry[['oracle_rmse','in_span_rmse','condition','projector_fro']].combine_first(cond[['oracle_rmse','in_span_rmse','condition']])
 mechanism=tasks.merge(offline,on=['suite','base','model'],how='left').merge(geom,left_on='model',right_index=True,how='left')
 put(mechanism,'task_mechanism')
 rng=np.random.default_rng(60630)
 allpairs=[];summary=[];seed=[];corr=[];comp=[];taskpairs=[]
 for panel,f in df.groupby('panel'):
    wide=f.pivot(index='key',columns='model',values='success')
    meta=f.drop_duplicates('key').set_index('key').loc[wide.index]
    order=[k for k in models+plan['controls']+plan['seeds'] if k in wide]
    wide=wide[order]
    complete=wide.dropna(subset=models) if set(models)<=set(order) else wide.iloc[:0]
    def boot(x):
        ids=x.index
        a=x.to_numpy(dtype=float)
        groups=pd.factorize(meta.loc[ids,'task'])[0]
        t=np.bincount(groups)
        sums=np.vstack([a[groups==j].sum(0) for j in range(len(t))])
        b=rng.multinomial(len(t),np.ones(len(t))/len(t),10000)
        tc=(b@sums)/(b@t)[:,None]
        draws=np.concatenate([a[rng.integers(len(a),size=(100,len(a)))].mean(1) for _ in range(100)])
        return draws,tc
    if len(complete): draws,tc=boot(complete[models])
    rows=[]
    for k in order:
        b=f[f.model==k];h=registry()[k]
        r=dict(model=k,seed=h['seed'],protocol=h['protocol'],planned=len(plan[panel]),macro=b.groupby('task').success.mean().mean(),tasks=b.task.nunique(),**stats(b.success))
        if k in models and len(complete):
            r.update(matched=len(complete),scene_lo=np.quantile(draws[:,models.index(k)],.025),scene_hi=np.quantile(draws[:,models.index(k)],.975))
        rows.append(r)
        v=mechanism.query('panel==@panel and model==@k')
        for prop in ['task_mae','horizon','tcp_m','variation','first_grip','stagnation','recovery','contact_steps','grasp_onsets']:
            w=v[[prop,'rate']].dropna()
            if len(w)>2 and w.nunique().min()>1:corr.append(dict(panel=panel,model=k,property=prop,tasks=len(w),rho=spearmanr(w[prop],w.rate).statistic))
    put(ci(pd.DataFrame(rows)),panel)
    for a,b in itertools.combinations(order,2):
        if b==adapt or (a,b)==(standard,qr):a,b=b,a
        if a in models and b in models and a!=adapt and b!=adapt and b not in refs and a in refs:a,b=b,a
        v=(wide[a]-wide[b]).dropna()
        if not len(v):continue
        z=meta.loc[v.index,['suite','base','task','category','state','instruction']].copy()
        z['panel']=panel;z['left']=a;z['right']=b;z['difference']=v;z['left_success']=wide[a];z['right_success']=wide[b]
        allpairs.append(z.reset_index())
        wins=int((v>0).sum());loss=int((v<0).sum())
        row=dict(panel=panel,left=a,right=b,n=len(v),wins=wins,losses=loss,delta=v.mean(),p=test(wins,loss),
         primary=panel=='ood' and [a,b] in plan['analysis']['primary_pairs'])
        if {a,b}<=set(models) and len(complete):
            i,j=models.index(a),models.index(b)
            row.update(matched=len(complete),matched_delta=(complete[a]-complete[b]).mean())
            for name,q in [('scene',draws),('task',tc)]:
                row[name+'_lo'],row[name+'_hi']=np.quantile(q[:,i]-q[:,j],[.025,.975])
        summary.append(row)
        if a in models and b in models:
            for (s,t),h in z.groupby(['suite','base']):
                x=h.difference;w=int((x>0).sum());l=int((x<0).sum())
                taskpairs.append(dict(panel=panel,suite=s,base=t,left=a,right=b,n=len(x),wins=w,losses=l,delta=x.mean(),p=test(w,l)))
    for k in [direct,pod,qr,adapt]:
        ks=[k.replace('_42_',f'_{j}_') for j in (42,43,44)]
        v=wide.reindex(columns=ks).dropna()
        row=dict(panel=panel,family=k,matched=len(v))
        for j,col in enumerate(ks):
            q=wide[col].dropna() if col in wide else pd.Series(dtype=float)
            row['n'+str(42+j)]=len(q);row['success'+str(42+j)]=q.sum() if len(q) else None
        if len(v):
            row.update(seed_sd=v.mean().std(),mean=v.values.mean(),disagree=(v.nunique(axis=1)>1).sum())
            dr,_=boot(v)
            row['lo'],row['hi']=np.quantile(dr.mean(1),[.025,.975])
        seed.append(row)
 if allpairs:put(pd.concat(allpairs),'paired_outcomes')
 if taskpairs:
    tp=pd.DataFrame(taskpairs);tp['holm']=holm(tp);put(tp,'task_paired')
 if summary:
    d=pd.DataFrame(summary)
    if d.primary.sum()==5:d.loc[d.primary,'holm']=holm(d[d.primary])
    put(d,'contrasts')
 put(pd.DataFrame(seed),'seed_results');put(pd.DataFrame(corr),'associations')
 d=df[df.pair.notna()].merge(df[['model','key','success']],left_on=['model','pair'],right_on=['model','key'],suffixes=('','_base'))
 d['delta']=d.success-d.success_base
 put(d[['model','key','pair','category','suite','base','success','success_base','delta']],'matched_nominal')
 for col in ['suite','category']:
    put(ci(df.groupby(['panel','model',col]).success.agg(n='size',success='sum',rate='mean').reset_index()),col)
if __name__=='__main__':main()
