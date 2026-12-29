import s6_check as legacy
from s6c_registry import *
import numpy as np,pandas as pd,fcntl
from s3_summary import target_grasps
cases={r['key']:r for panel in ('nominal','ood') for r in plan[panel]}
legacy.cases=cases
legacy.weights=registry()
legacy.digest=digest
cache=D/'checks'
cache.mkdir(exist_ok=True)
def vector(x):return json.dumps(x.tolist(),separators=(',',':'))
def verify(p):
 row,events,mech=legacy.check(p)
 z=legacy.raw(p)
 m=z['meta']; r=cases[m['key']];n=m['steps']
 assert m['horizon']==r['horizon'] and m['interval']==8
 assert z['joint'].shape==(n+1,7) and z['contacts'].shape==(n+1,)
 assert np.isfinite(z['joint']).all() and np.isfinite(z['reset_joint']).all()
 tcp=z['tcp'];speed=np.linalg.norm(np.diff(tcp,axis=0),axis=1)
 g=target_grasps(z)
 onset=np.flatnonzero(np.diff(g.astype(int),prepend=0)>0)
 goal=z['goal'].sum(1)
 stalls=np.convolve(speed,np.ones(20),'valid')<.005 if n>=20 else np.array([],bool)
 resumed=bool(len(stalls) and any(speed[j+20:].sum()>.03 for j in np.flatnonzero(stalls)))
 c=z['contacts']
 info=registry()[m['model']]
 row.update(base=r['base'],state=r['state'],difficulty=r['difficulty'],seed=info['seed'],protocol=info['protocol'],checkpoint=info['sha256'],
   original_instruction=labels[r['suite'],r['base']],instruction=r['instruction'],horizon=m['horizon'],duration_s=n/20,peak_mib=m['peak']/2**20,
   tcp_m=float(speed.sum()),variation=float(np.linalg.norm(np.diff(z['sent'][:,:6],axis=0),axis=1).mean()) if n>1 else 0,
   contact_steps=int((c>0).sum()),contact_onsets=int((np.diff((c>0).astype(int))>0).sum()),grasp_onsets=int((np.diff(z['grasp'].astype(int),axis=0)>0).sum()),
   target_grasp_steps=onset.tolist(),regrasp=int(len(onset)>1),stagnant=int(stalls.any()),resumed=int(resumed),
   first_grip=events[0]['t'] if events else None,gripper_events=[e['t'] for e in events],max_goals=int(goal.max()),
   goal_changes=[[int(j),int(goal[j])] for j in np.flatnonzero(np.diff(goal,prepend=-1))],
   joint=vector(z['joint'][0]),reset_joint=vector(z['reset_joint'][0]),tcp=vector(tcp[0]),quat=vector(z['quat'][0]),
   reset_tcp=vector(z['reset_tcp'][0]),first_command=vector(z['planned'][0]),response=vector(tcp[1]-tcp[0]),dq=vector(z['joint'][1]-z['joint'][0]),
   pair=r.get('pair'),**mech)
 return row
labels={(r['suite'],r['base']):r['instruction'] for r in plan['nominal']}
def audit():
 lock=(D/'verify.lock').open('a')
 fcntl.flock(lock,fcntl.LOCK_EX)
 rows=[]
 for p in sorted((E/'episodes').glob('*.npz')):
    q=cache/(p.stem+'.json')
    if q.exists():
        a=json.loads(q.read_text());assert a['sha256']==sha(p)
    else:
        a=verify(p)
        t=q.with_suffix('.tmp')
        t.write_text(json.dumps(a,default=lambda x:x.item(),allow_nan=False));t.replace(q)
    rows.append(a)
 df=pd.DataFrame(rows)
 assert not df.duplicated(['key','model']).any()
 for k in ['first_hidden_sha','post_sha']:
    assert df.groupby('key')[k].nunique().max()==1,k
 tab=df[df.category=='Robot Initial States'].copy()
 by=df.set_index(['model','key'])
 for col in ['tcp','joint','reset_tcp','reset_joint']:
    tab[col+'_displacement']=[np.linalg.norm(np.array(json.loads(getattr(r,col)))-json.loads(by.loc[(r.model,r.pair),col])) if (r.model,r.pair) in by.index else None for r in tab.itertuples()]
 for d,p in [(df,D/'episodes.csv'),(tab,R/'tables/stage6c_robot_init.csv')]:
    t=p.with_suffix('.tmp');d.to_csv(t,index=False);t.replace(p)
 print('Verified',len(df),'scenes',df.key.nunique(),'peak MiB',df.peak_mib.max(),'queries',df.queries.sum())
if __name__=='__main__':audit()
