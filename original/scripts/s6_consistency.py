"""Final cross-checks. Do not count pilot repeats or nominal checks as OOD samples."""
from s6_summary import *
from s6_recover import B,expected
from collections import Counter

records=read(tables/'stage6_resume_registry.csv')
assert len(records)==sum(1 for _ in expected())
assert all(q['status']=='VERIFIED COMPLETE' for q in records)
assert len({q['trace'] for q in records})==len(records)
episodes=read(D/'episodes.csv')
assert {r['trace']:r['sha256'] for r in episodes}=={r['trace']:r['sha256'] for r in records}
expected_cells=Counter((q['panel'],q['interval'],q['model']) for q in records)
summary=read(tables/'stage6_ood.csv')
assert len(summary)==len(expected_cells)
index={(r['model'],r['key'],r['stride']):r for r in episodes}
assert len(index)==len(records)
for path in [tables/'stage6_ood.csv',B/'stage6_ood.csv']:
    for r in read(path):
        tags=r['panel'],r['interval'],r['model']
        assert int(r['n'])==expected_cells[tags]
        rs=[index[r['model'],q['key'],r['interval']] for q in plan[r['panel']]]
        assert sum(int(q['success']) for q in rs)==int(r['success'])
        if path.parent==tables:
            for label in ('category','task'):
                part=[q for q in read(tables/f'stage6_{label}_results.csv') if (q['panel'],q['interval'],q['model'])==tags]
                assert sum(int(q['success']) for q in part)==int(r['success'])
                assert sum(int(q['n']) for q in part)==int(r['n'])
for name in (tables/'stage6_paired_outcomes.csv',B/'stage6_paired_outcomes.csv'):
    for q in read(name):
        for side in ('left','right'):
            model,_,step=q[side].partition('@')
            assert index[model,q['scene'],step or q['interval']]['success']==q[side+'_success']
        assert int(q['difference'])==int(q['left_success'])-int(q['right_success'])
for q in read(tables/'stage6_contrasts.csv'):
    assert sum(int(q[k]) for k in ('wins','losses','both','neither'))==int(q['n'])
    assert abs(float(q['estimate'])-(int(q['wins'])-int(q['losses']))/int(q['n']))<1e-10
assert sum(int(q['events']) for q in episodes)==len(read(D/'gripper.csv'))
assert len(read(tables/'stage6_seed_results.csv'))==8
assert len(read(D/'seed_contrasts.csv'))==4
assert len(read(D/'temporal.csv'))==4
assert len(read(D/'resume_nominal.csv'))==340
assert all(q['status']=='VERIFIED COMPLETE' for q in read(D/'resume_nominal.csv'))
assert sum(int(q['episodes']) for q in read(D/'replay.csv'))==len(records)
assert max(float(q['max_abs']) for q in read(D/'replay.csv'))<1e-5
assert sum(r['pilot_exact']=='1' for r in episodes)==38
for q in read(D/'nominal.csv'):
    assert q['sha256']==sha(R/q['trace'])
print('PASS',len(records),'verified OOD traces,',len(summary),'complete cells')
