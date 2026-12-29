from s43_panel import R,E,D,tests,ck,sha256,json
from s3_verify import cases,decode
from scipy.spatial.transform import Rotation
import numpy as np
import csv,sys


def write(path,rows):
    with path.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def verify(k,hz,stride,r,path):
    with np.load(path) as f:
        z=dict(f)
    m=json.loads(str(z['meta']))
    assert (m['model'],m['hz'],m['stride'],m['key'])==(k,hz,stride,r['key'])
    assert m['checkpoint']==sha256(ck(k).read_bytes()).hexdigest()
    with np.load(R/'experiments/s3_repeat/episodes'/('original__'+r['key']+'.npz')) as f:
        original=json.loads(str(f['meta']))
        np.testing.assert_array_equal(z['initial'],f['initial'])
        assert original['instruction']==m['instruction']
        if hz==20:
            np.testing.assert_allclose(z['post'],f['post'],atol=1e-9,rtol=0)
        assert m['horizon']*20==original['horizon']*hz
    n=m['steps']
    assert m['success'] or n==m['horizon']
    assert not z['goal'][:-1].all(1).any() and z['goal'][-1].all()==m['success']
    np.testing.assert_array_equal(z['normalized'],z['matched'][list(z['heads']).index(k)])
    np.testing.assert_array_equal(z['boundary'],np.arange(0,n,stride))
    np.testing.assert_allclose(z['sim_time'],.5+np.arange(n)/hz,atol=1e-8,rtol=0)
    raw,u=decode(z['normalized'],r['suite'])
    np.testing.assert_allclose(z['decoded'],raw,atol=1e-7,rtol=0)
    np.testing.assert_allclose(z['planned'],u,atol=1e-7,rtol=0)
    if hz==10:
        v=u[:,1::2].copy()
        v[:,:,:3]+=u[:,::2,:3]
        a=Rotation.from_rotvec(np.clip(u[:,:,3:6],-1,1).reshape(-1,3)*.5).as_matrix()
        v[:,:,3:6]=2*Rotation.from_matrix(a[1::2]@a[::2]).as_rotvec().reshape(-1,4,3)
        u=v
    expected=u[:,:stride].reshape(-1,7)[:n]
    np.testing.assert_allclose(z['sent'],expected,atol=2e-6,rtol=0)
    clipped=np.clip(z['sent'][:,:3],-1,1)*.05
    np.testing.assert_allclose(clipped,z['target_delta'],rtol=0,atol=1e-10)
    actual=np.diff(z['tcp'],axis=0)
    length=lambda a: float(np.linalg.norm(a,axis=1).sum())
    return dict(model=k,hz=hz,stride=stride,key=r['key'],success=m['success'],original=original['success'],
                steps=n,queries=len(z['boundary']),seconds=n/hz,
                target_path_m=length(clipped),tcp_path_m=length(actual),
                error_sse=float(((actual-clipped)**2).sum()),saturated=int((abs(z['sent'][:,:3])>1).any(1).sum()),
                decode_max=float(abs(z['sent']-expected).max()),path=str(path.relative_to(R)),
                sha256=sha256(path.read_bytes()).hexdigest())


out=[]
agg=[]
for k,hz,stride in tests:
    episodes=[]
    for r in cases:
        path=E/'episodes'/f"{k}_{hz}_{stride}__{r['key']}.npz"
        if '--partial' in sys.argv and not path.exists():continue
        episodes.append(verify(k,hz,stride,r,path))
    if not episodes:continue
    out.extend(episodes)
    total=lambda key:sum(r[key] for r in episodes)
    n=total('steps')
    agg.append(dict(model=k,hz=hz,stride=stride,replan_s=stride/hz,success=total('success'),
        episodes=len(episodes),retained=sum(r['success'] and r['original'] for r in episodes),
        steps=n,queries=total('queries'),mean_target_norm_mm=1000*total('target_path_m')/n,
        mean_tcp_step_mm=1000*total('tcp_path_m')/n,tcp_target_rmse_mm=1000*np.sqrt(total('error_sse')/(3*n)),
        saturated_steps=total('saturated'),max_decode_error=max(r['decode_max'] for r in episodes),
        failures='|'.join(r['key'] for r in episodes if not r['success'])))
if '--partial' not in sys.argv:
    write(D/'episodes.csv',out)
    write(R/'tables/stage4_integrated_rollouts.csv',agg)
for r in agg:
    print(r['model'],r['hz'],r['stride'],r['success'],r['episodes'],r['queries'])
