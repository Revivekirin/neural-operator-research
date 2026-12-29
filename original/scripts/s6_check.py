"""Validate traces independently of the online policy and export raw episode rows."""
from s6_registry import E,D,R,sha,digest,plan,registry
from s3_verify import decode
from s3_summary import phase
import numpy as np
import os,sys,json,csv,hashlib
from collections import Counter
L=R.parent/'libero_operator_analysis'
tables=R/'tables'
cases={r['key']:r for panel in ('pilot','confirm') for r in plan[panel]}
weights=registry()
weights['original']=dict(sha256=plan['weights']['.runtime/hub/action_head--300000_checkpoint.pt'])


def write(path,rows):
    if not rows:raise ValueError(path)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def raw(path):
    with np.load(path) as f:z=dict(f)
    z['meta']=json.loads(str(z['meta']))
    return z


def checksum(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def check(path,nominal=False):
    z=raw(path)
    m=z['meta']
    n=m['steps']
    k,key=m['model'],m['key']
    stride=m.get('interval',8)
    b=z['boundary']
    np.testing.assert_array_equal(b,np.arange(0,n,stride))
    assert z['normalized'].shape==(len(b),8,7)
    assert z['sent'].shape==(n,7)
    assert z['tcp'].shape==(n+1,3) and z['quat'].shape==(n+1,4)
    assert z['goal'].shape==(n+1,len(m['goals'])) and z['fingers'].shape==(n+1,2)
    assert z['grasp'].shape==(n+1,len(m['objects']))
    assert (m['success'] or n==m['horizon']) and n<=m['horizon']
    done=z['goal'].all(1)
    assert done[-1]==m['success'] and not done[:-1].any(),path
    for name in ('tcp','quat','fingers','normalized','head_ms','query_ms'):
        assert np.isfinite(z[name]).all()
    assert z['head_ms'].shape==z['query_ms'].shape==(len(b),)
    assert (z['head_ms']>0).all() and (z['query_ms']>0).all()
    assert m['unnorm']==m['suite']+'_no_noops'
    decoded,plan_cmd=decode(z['normalized'],m['suite'])
    sent=plan_cmd[:,:stride].reshape(-1,7)[:n]
    for a,t in ((decoded,z['decoded']),(plan_cmd,z['planned']),(sent,z['sent'])):
        np.testing.assert_allclose(a,t,atol=1e-7,rtol=0)
    if nominal:
        return int(m['success'])
    r=cases[key]
    assert (r['panel'],r['suite'],r['name'],r['category'],r['instruction'])==tuple(m[a] for a in ('panel','suite','task','category','instruction'))
    assert m['manifest']==digest and m['checkpoint']==weights[k]['sha256']
    assert checksum(z['initial'])==r['initial_sha256']
    assert path.name==f'{k}__{key}__{stride}.npz'
    assert z['hidden_index'][0]==0 and z['hidden_bf16'].shape==(len(z['hidden_index']),56,4096)
    exact=''
    if k=='original' and r['panel']=='pilot' and stride==8:
        with np.load(L/r['source']) as old:
            np.testing.assert_allclose(old['state'][10],z['post'],atol=1e-9,rtol=0)
            exact=int(np.array_equal(old['sent'][10:],sent))
    first=np.flatnonzero(np.diff(sent[:,6],prepend=-1))
    events=[dict(model=k,key=key,stride=stride,t=int(i),command=float(sent[i,6]),gap=float(abs(np.diff(z['fingers'][i])[0]))) for i in first]
    row=dict(model=k,key=key,panel=r['panel'],suite=m['suite'],task=r['original'],task_id=r['task'],category=m['category'],
        stride=stride,success=int(m['success']),steps=n,queries=len(b),events=len(first),phase=phase(z),
        head_ms=float(np.median(z['head_ms'])),query_ms=float(np.median(z['query_ms'])),
        sim_seconds=m['seconds'],max_decode_error=float(abs(sent-z['sent']).max()),pilot_exact=exact,
        first_hidden_sha=checksum(z['hidden_bf16'][0]),post_sha=checksum(z['post']),
        trace=str(path.relative_to(R)),sha256=sha(path))
    mech={}
    if 'basis' in z:
        T=z['basis'].astype(float)
        c=z['coefficients'].astype(float)
        assert c.shape[-1]==(3 if weights[k].get('continuous') else 7)
        np.testing.assert_allclose(T@c,z['normalized'][...,:c.shape[-1]],atol=1e-5,rtol=0)
        s=np.linalg.svd(T,compute_uv=False)
        p=s/s.sum(-1,keepdims=True)
        all_s=np.linalg.svd(T.transpose(1,0,2).reshape(8,-1),compute_uv=False)
        mech=dict(condition=float((s[:,0]/s[:,-1]).mean()),effective_rank=float(np.exp(-(p*np.log(p)).sum(-1)).mean()),
            coeff_norm=float(np.linalg.norm(c,axis=(1,2)).mean()),basis_change=float(np.linalg.norm(T-T[:1],axis=(1,2)).mean()),
            span_rank=int((all_s>all_s[0]*1e-5).sum()))
    return row,events,mech


if __name__=='__main__':
    import fcntl
    guard=(E/'trace_check.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX)
    rows,events,diagnostics=[],[],[]
    cache=D/'checks'
    cache.mkdir(exist_ok=True)
    for f in sorted((E/'episodes').glob('*.npz')):
        out=cache/(f.stem+'.json')
        if out.exists() and out.stat().st_mtime>f.stat().st_mtime:
            row,ev,mech=json.loads(out.read_text())
            assert row['sha256']==sha(f)
        else:
            row,ev,mech=check(f)
            out.write_text(json.dumps([row,ev,mech]))
        rows.append(row)
        events.extend(ev)
        if mech:diagnostics.append(dict(model=row['model'],key=row['key'],stride=row['stride'],**mech))
    assert len(set((r['model'],r['key'],r['stride']) for r in rows))==len(rows)
    print('Verified',len(rows),'episodes',len(events),'gripper events',sum(r['queries'] for r in rows),'queries')
    for field in ['post_sha','first_hidden_sha']:
        bad=[key for key in cases if len({r[field] for r in rows if r['key']==key})>1]
        print(field,'mismatches',bad)
        assert not bad
    print('pilot action parity',Counter(r['pilot_exact'] for r in rows if r['pilot_exact']!=''))
    write(D/'episodes.csv',rows)
    write(D/'gripper.csv',events)
    if diagnostics:write(D/'geometry.csv',diagnostics)
