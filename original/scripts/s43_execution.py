"""Compare interventions at matched initial scenes and overlapping physical timestamps."""
from s43_panel import R,D,E,json
from s3_verify import cases
from s43_metrics import write
import numpy as np


def load(k,r):
    path=E/'episodes'/f"adaptive_4_{k}__{r['key']}.npz"
    with np.load(path) as z:
        return dict(z)


rows=[]
for scene in cases:
    nominal=load('20_8',scene)
    for key in ('20_4','10_4'):
        trial=load(key,scene)
        hz=int(key.split('_')[0])
        np.testing.assert_array_equal(nominal['initial'],trial['initial'])
        earlier=nominal['tcp'][::20//hz]
        n=min(len(earlier),len(trial['tcp']))
        distance=np.linalg.norm(earlier[:n]-trial['tcp'][:n],axis=1)
        p=trial['planned']
        used=len(trial['sent'])
        dropped=(p[:,::2,6]!=p[:,1::2,6]).flatten()[:used] if hz==10 else np.zeros(used,bool)
        rows.append(dict(scene=scene['key'],variant=key,baseline_success=json.loads(str(nominal['meta']))['success'],
            success=json.loads(str(trial['meta']))['success'],settled_state_max=float(abs(nominal['post']-trial['post']).max()),
            tcp_initial_mm=distance[0]*1000,tcp_max_mm=distance.max()*1000,tcp_mean_mm=distance.mean()*1000,
            first_plan_max=float(abs(nominal['planned'][0]-p[0]).max()),steps=used,gripper_pair_disagreements=int(dropped.sum()),
            rotation_clip=int((abs(trial['sent'][:,3:6])>1).any(1).sum())))
write(D/'interventions.csv',rows)
