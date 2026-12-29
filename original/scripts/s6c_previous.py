from s6_registry import *
import numpy as np,pandas as pd
from scipy.stats import binomtest
T=R/'tables'
df=pd.read_csv(T/'stage6_resume_registry.csv',keep_default_na=False)
assert len(df)==2164 and set(df.status)=={'VERIFIED COMPLETE'}
sc={r['key']:r for g in ['pilot','confirm'] for r in plan[g]}
idx={}
a=[]
for r in df.itertuples():
 p=R/r.trace
 assert sha(p)==r.sha256 and r.manifest_sha256==digest
 q=sc[r.scene]
 with np.load(p) as z:
    m=json.loads(str(z['meta']))
    assert m['success']==r.success and m['model']==r.model and z['goal'][-1].all()==r.success
    idx[r.model,r.scene,r.interval]=r.success
    a.append(dict(base=q['base'],instruction=q['instruction'],duration=m['steps']/20,queries=len(z['boundary']),path_m=np.linalg.norm(np.diff(z['tcp'],axis=0),axis=1).sum(),grips=np.count_nonzero(np.diff(z['sent'][:,6],prepend=-1)),grasps=np.sum(np.diff(z['grasp'].astype(int),axis=0)>0)))
for r in pd.read_csv(T/'stage6_paired_outcomes.csv').itertuples():
 for side in ('left','right'):
    k,_,step=getattr(r,side).partition('@')
    assert idx[k,r.scene,int(step or r.interval)]==getattr(r,side+'_success')
df=pd.concat([df,pd.DataFrame(a)],axis=1).merge(pd.read_csv(R/'diagnostics/stage6/episodes.csv')[['model','key','stride','phase']],left_on=['model','scene','interval'],right_on=['model','key','stride'],validate='1:1')
df.to_csv(R/'diagnostics/stage6c/previous.csv',index=False)
keys=['panel','interval','model','protocol','training_seed','suite','base','task']
def group(keys):
 d=df.groupby(keys).agg(n=('success','size'),success=('success','sum'),rate=('success','mean'),duration_s=('duration','mean'),replans=('queries','mean'),tcp_m=('path_m','mean'),gripper_events=('grips','sum'),grasp_events=('grasps','sum'),phases=('phase',lambda x:json.dumps(x.value_counts().to_dict()))).reset_index()
 d[['lo','hi']]=[tuple(binomtest(x.success,x.n).proportion_ci()) for x in d.itertuples()]
 return d
d=group(keys)
assert len(d)==len(pd.read_csv(T/'stage6_task_results.csv'))
d.to_csv(T/'stage6_task_detail.csv',index=False)
group(keys+['category']).to_csv(T/'stage6_task_perturbation.csv',index=False)
rows=[]
for tags,b in df.groupby(keys+['category']):
 for k in ('original','step_direct_4_42_B','step_pod_4_42_B'):
    x=[r.success-idx[k,r.scene,r.interval] for r in b.itertuples() if (k,r.scene,r.interval) in idx]
    rows.append([*tags,k,len(x),x.count(1) if x else None,x.count(-1) if x else None])
pd.DataFrame(rows,columns=keys+['category','reference','matched','wins','losses']).to_csv(T/'stage6_task_paired.csv',index=False)
print(len(df),len(d),len(rows))
