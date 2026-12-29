"""Freeze only IDs, assets, validation-selected heads and analysis rules."""
import hashlib,json,os,csv,runpy,random,io,contextlib
from pathlib import Path
import numpy as np
from libero.libero import benchmark
R=Path(os.environ['AO_ROOT'])
L=Path.cwd()
M=R/'manifests/stage6_evaluation.json'
P=L/'.runtime/plus/libero/libero'
assert str(P.resolve()) in str(Path(benchmark.__file__).resolve())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(name):return list(csv.DictReader((R/'tables'/name).open()))
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
cats=json.loads((P/'benchmark/task_classification.json').read_text())
base=runpy.run_path('.runtime/base/libero/libero/benchmark/libero_suite_task_map.py')['libero_task_map']
pilot_ids=[{k:r[k] for k in ('key','suite','original','state','category','task','source','source_sha256')} for r in read('D_plus.csv')]
assert len(pilot_ids)==38
suites={}
with contextlib.redirect_stdout(io.StringIO()):
    for s in cats:suites[s]=benchmark.get_benchmark(s)()
def freeze(s,i,key,panel):
    v=cats[s][i]
    task=suites[s].get_task(i)
    assert task.name==v['name'] and i==v['id']-1
    name=task.name
    orig=max((n for n in base[s] if name.startswith(n+'_')),key=len)
    state=suites[s].get_task_init_states(i)[0]
    assert np.isfinite(state).all() and state.ndim==1
    bddl=P/'bddl_files'/s/(name.split('_view_')[0]+'.bddl')
    return dict(key=key,panel=panel,suite=s,base=base[s].index(orig),original=orig,task=i,
        name=name,category=v['category'],difficulty=v['difficulty_level'],state=0,
        instruction=task.language,initial_sha256=digest(state),bddl_sha256=sha(bddl))
pilot=[]
for r in pilot_ids:
    a=freeze(r['suite'],int(r['task']),r['key'],'pilot')
    assert a['category']==r['category'] and a['original']==r['original'] and int(r['state'])==0 and a['base']<5
    with np.load(L/r['source']) as old:
        assert digest(old['initial'])==a['initial_sha256']
    a.update(source=r['source'],source_sha256=r['source_sha256'])
    pilot.append(a)
groups=['Robot Initial States','Objects Layout','Camera Viewpoints','Sensor Noise','Language Instructions','Background Textures','Light Conditions']
rng=random.Random(60717)
def independent(panel,used):
    rows=[]
    for j,s in enumerate(cats):
        order=list(range(5,10))
        rng.shuffle(order)
        for n,b in enumerate(order*2):
            g=groups[(n+j)%3 if n<6 else n-3]
            opts=[i for i,v in enumerate(cats[s]) if v['name'].startswith(base[s][b]+'_') and v['category']==g and (s,i) not in used]
            i=rng.choice(opts)
            used.add((s,i))
            rows.append(freeze(s,i,f'{panel}_{s}_{i}',panel))
    return rows
used={(r['suite'],r['task']) for r in pilot}
confirm=independent('confirm',used)
reserve=independent('reserve',used)
assert len(used)==118
weights=json.loads((R/'manifests/verified_weights.json').read_text())
bank={r['key']:r for r in read('stage2b_checkpoints.csv')+read('stage4_conditioned.csv')}
baseline=['original']+[n+'_B_42' for n in ('step','gru','coord','pod','deep4')]
def factorial(seed):
    return [f'{e}_{d}_4_{seed}_B' for e in ('step','token') for d in ('direct','pod','standard','qr')]
main=baseline+factorial(42)
repeat=factorial(43)+factorial(44)
heads={}
for k in main+repeat:
    if k=='original':continue
    a=bank[k]
    assert sha(R/a['path'])==a['sha256']
    heads[k]={f:a[f] for f in ('path','sha256','epoch')}
adaptive=['step_conditioned_4_42_B','step_warp_4_42_B']
plan=dict(protocol=dict(training='Expert B only',seed=7,env_seed=0,model_seed=42,additional_seeds=[43,44],
        selection='minimum nominal validation MAE including epoch 0, first tie per fixed architecture and seed',
        scene_seed=60717,chunk=8,replan=8,wait=10,hz=20,render=256,preprocess=224,action='official unnormalization and binary gripper, no correction',
        horizons='OFT TASK_MAX_STEPS',init='official get_task_init_states(task)[0]',sim='LIBERO-Plus',time_probe='secondary matched step QR, POD and continuous B, replan 4 vs 8, unchanged simulator and action times',
        inference='raw paired percentage-point differences, 10000 paired scene bootstrap draws with seed 60717, tasks sensitivity, H5 Spearman across B heads, no seed pooling as independent scenes',
        expansion='pilot primary first, independent confirm primary next if runtime allows, adaptive on both, extra seeds pilot in matched panels, no success-dependent filtering; reserve kept unseen for later design',
        hypotheses=['QR - standard within encoder','QR - POD within encoder','adaptive - step QR','change under interval 4 vs 8 for continuous relative to fixed QR','validation MAE association with OOD success','operator - step MLP']),
    primary=main,additional=repeat,adaptive=adaptive,
    continuous_rule='First completed Stage 4-3 step rank 4 Expert B seed 42 continuous family by lexical name among available validated architectures at registration, minimum nominal validation MAE epoch; subsequent designs using pilot or confirm require reserve.',
    heads=heads,weights=weights,plus_revision=json.loads((R/'manifests/research_manifest.json').read_text())['repos_relative_to_dependency_root']['.runtime/plus'],
    categories=groups,classification_sha256=sha(P/'benchmark/task_classification.json'),pilot=pilot,confirm=confirm,reserve=reserve)
encoded=json.dumps(plan,sort_keys=True,indent=2)+'\n'
if M.exists():assert M.read_text()==encoded
else:
    with M.open('x') as f:f.write(encoded)
    M.with_suffix('.sha256').write_text(sha(M)+'  manifests/'+M.name+'\n')
print(sha(M),len(pilot),len(confirm),len(reserve))
