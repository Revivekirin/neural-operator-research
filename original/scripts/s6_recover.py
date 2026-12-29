"""Read-only trajectory reconciliation. No hash-only shortcuts on first and final audits."""
from s6_check import *
from pathlib import Path
import fcntl
B=D/'before_recovery'
H={'libero_spatial':220,'libero_goal':300,'libero_object':280,'libero_10':520}
identity='step_identity_4_42_B'


def locked(p):
    if not p.exists():return False
    with p.open('rb') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
    return False


def expected():
    for panel in ('pilot','confirm'):
        for name,labels in [('primary',plan['primary']),('adaptive',plan['adaptive']),
                           ('identity',[identity]),('additional',plan['additional'] if panel=='pilot' else [])]:
            for k in labels:
                for r in plan[panel]:yield name,k,r,8
    probe=json.loads((D/'time_probe.json').read_text())
    for k in probe['models']:
        for r in plan['pilot']:yield 'time_probe',k,r,4
    for k,v in weights.items():
        if v.get('continuous'):
            for panel,stride in [('pilot',8),('confirm',8),('pilot',4)]:
                for r in plan[panel]:yield 'continuous',k,r,stride


def audit():
    records=[]
    seen=set()
    answers={}
    refs={}
    previous={r['trace']:r['sha256'] for r in csv.DictReader((B/'episodes.csv').open())}
    for k,info in weights.items():
        p=R/info['path'] if k!='original' else L/'.runtime/hub/action_head--300000_checkpoint.pt'
        assert sha(p)==info['sha256'],p
    for group,k,r,stride in expected():
        key=r['key']
        name=f'{k}__{key}__{stride}'
        p=E/'episodes'/(name+'.npz')
        lock=E/'locks'/name
        rel=str(p.relative_to(R))
        record=dict(group=group,panel=r['panel'],model=k,architecture=k if k=='original' else '_'.join(k.split('_')[:-2]),
            checkpoint_sha256=weights[k]['sha256'],protocol='frozen' if k=='original' else 'B',
            training_seed=next((i for i in (42,43,44) if str(i) in k.split('_')),''),
            suite=r['suite'],task=r['original'],plus_task_id=r['task'],category=r['category'],scene=key,
            state_id=r['state'],initial_sha256=r['initial_sha256'],eval_seed=7,env_seed=0,hz=20,chunk=8,
            interval=stride,wait=10,render=256,preprocess=224,manifest_sha256=digest,trace=rel)
        status='MISSING'
        err=hashval=success=''
        if name in seen:status='DUPLICATE'
        elif locked(lock):status='RUNNING'
        elif p.exists():
            try:
                row,_,_=check(p)
                hashval=row['sha256']
                assert rel not in previous or hashval==previous[rel]
                with np.load(p) as z:
                    assert json.loads(str(z['meta']))['horizon']==H[r['suite']]
                    assert z['hidden_bf16'].dtype==np.int16 and np.array_equal(z['hidden_index'],sorted({0,len(z['boundary'])//2}))
                    assert np.isfinite(z['post']).all() and z['post'].shape==z['initial'].shape
                    if k.startswith(('pod_','deep4_','step_','token_')) and k!='step_B_42' and group!='continuous':
                        assert z['basis'].shape[0]==z['coefficients'].shape[0]==len(z['boundary'])
                ref=(row['post_sha'],row['first_hidden_sha'])
                assert refs.setdefault(key,ref)==ref
                assert row['pilot_exact']!=0
                status='VERIFIED COMPLETE'
                success=row['success']
                answers[k,key,stride]=success
            except Exception as exc:
                status='CORRUPTED'
                err=repr(exc)
        elif lock.exists() or p.with_suffix('.part').exists():status='INTERRUPTED'
        seen.add(name)
        records.append(dict(**record,status=status,sha256=hashval,success=success,integrity='pass' if status=='VERIFIED COMPLETE' else err or 'pending'))
    unexpected=set(p.stem for p in (E/'episodes').glob('*.npz'))-seen
    assert not unexpected,unexpected
    for r in csv.DictReader((B/'stage6_ood.csv').open()):
        hits=[answers[r['model'],s['key'],int(r['interval'])] for s in plan[r['panel']]]
        assert (sum(hits),len(hits))==(int(r['success']),int(r['n']))
    for r in csv.DictReader((B/'stage6_paired_outcomes.csv').open()):
        for side in ('left','right'):
            assert answers[r[side],r['scene'],int(r['interval'])]==int(r[side+'_success'])
    counts=Counter(r['status'] for r in records)
    print(counts,Counter(r['group'] for r in records if r['status']=='VERIFIED COMPLETE'))
    assert len({r['sha256'] for r in records if r['sha256']})==len(answers)
    return records


def nominal():
    rows=[]
    for r in csv.DictReader((tables/'C_nominal.csv').open()):
        base=raw(R/'experiments/s3_repeat/episodes'/('original__'+r['key']+'.npz'))
        for k in ['pod_B_42']+plan['additional']:
            name=k+'__'+r['key']
            p=E/'nominal/episodes'/(name+'.npz')
            lock=E/'nominal/locks'/name
            status='RUNNING' if locked(lock) else 'INTERRUPTED' if lock.exists() else 'MISSING'
            if p.exists():
                check(p,True)
                z=raw(p)
                assert z['meta']['model']==k and z['meta']['key']==r['key']
                np.testing.assert_array_equal(z['initial'],base['initial'])
                np.testing.assert_allclose(z['post'],base['post'],rtol=0,atol=1e-9)
                np.testing.assert_array_equal(z['matched'][list(z['heads']).index(k)],z['normalized'])
                status='VERIFIED COMPLETE'
            rows.append(dict(model=k,key=r['key'],trace=str(p.relative_to(R)),status=status,sha256=sha(p) if p.exists() else ''))
    print('nominal',Counter(r['status'] for r in rows))
    return rows


if __name__=='__main__':
    guard=(E/'registry.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX)
    records=audit()
    nom=nominal()
    for path,rows in [(tables/'stage6_resume_registry.csv',records),(D/'resume_nominal.csv',nom)]:
        dest=B/path.name
        if not dest.exists():write(dest,rows)
        prior={r['trace']:r for r in csv.DictReader(dest.open())}
        for r in rows:
            before=prior.get(r['trace'],{})
            r['before']=before.get('status','MISSING')
            if r['before']=='VERIFIED COMPLETE':
                assert r['sha256']==before['sha256'] and r['status']==r['before']
        tmp=path.with_suffix('.tmp')
        write(tmp,rows)
        tmp.replace(path)
    audit_rows=[{a:q[a] for a in ['trace','model','scene','panel','interval','before','status','integrity','success','sha256']} for q in records]
    for q,r in zip(audit_rows,records):
        q['preserved']=int(r['before']=='VERIFIED COMPLETE' and r['status']=='VERIFIED COMPLETE')
        q['newly_completed']=int(r['before']!='VERIFIED COMPLETE' and r['status']=='VERIFIED COMPLETE')
    tmp=tables/'stage6_integrity.tmp'
    write(tmp,audit_rows)
    tmp.replace(tables/'stage6_integrity.csv')
    assert not any(r['status'] in ('CORRUPTED','DUPLICATE') for r in records)
