"""Two invocations, one per official Python environment. No outcome selection."""
import os,hashlib,json,csv,random,collections,contextlib,io
from pathlib import Path
import numpy as np
from libero.libero import benchmark
from s6_registry import R,sha,registry,plan as old,digest
bench=os.environ['BENCH']
root=Path('.runtime')/bench/'libero/libero'
assert root.resolve() in Path(benchmark.__file__).resolve().parents
M=R/'manifests/stage6c_evaluation.json'
A=R/'diagnostics/stage6c/base.json'
def save(p,obj):
    data=json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if p.exists():assert p.read_text()==data
    else:
        with p.open('x') as h:h.write(data)
def read(p):
    with p.open() as h:return list(csv.DictReader(h))
def state_hash(x):
    assert x.ndim==1 and np.isfinite(x).all()
    return hashlib.sha256(x.tobytes()).hexdigest()
limits=dict(libero_spatial=220,libero_object=280,libero_goal=300,libero_10=520)
with contextlib.redirect_stdout(io.StringIO()):
    suites={s:benchmark.get_benchmark(s)() for s in limits}
def record(s,i,j,panel,b,name,g,d,x):
    t=suites[s].get_task(i)
    return dict(key=f'{panel}_{s}_{i}_{j}',panel=panel,suite=s,task=i,state=j,base=b,original=name,
                name=t.name,instruction=t.language,category=g,difficulty=d,horizon=limits[s],
                initial_sha256=state_hash(x),bddl_sha256=sha(root/'bddl_files'/s/(t.name.split('_view_')[0]+'.bddl')))
rng=random.Random(60629)
prior=read(Path('tables/episodes.csv'))
if bench=='base':
    rows=[]
    assert max(int(r['state']) for r in prior)<10
    for s,u in suites.items():
        for b in range(10):
            t=u.get_task(b)
            a=u.get_task_init_states(b)
            seen={state_hash(x) for x in a[:10]}
            pool=list(range(10,len(a)));rng.shuffle(pool)
            for j in pool:
                h=state_hash(a[j])
                if h in seen:continue
                seen.add(h)
                rows.append(record(s,b,j,'nominal',b,t.name,'Original',None,a[j]))
                if len(rows)%10==0:break
            assert len(rows)%10==0
    assert len(rows)==400
    save(A,rows)
    quit()
nom=json.loads(A.read_text())
excluded={(r['suite'],r['task']) for panel in ['pilot','confirm','reserve'] for r in old[panel]}
excluded.update((r['suite'],int(r['task'])) for r in prior if r['category']!='Original')
file=root/'benchmark/task_classification.json'
assert sha(file)==old['classification_sha256']
cats=json.loads(file.read_text())
groups=old['categories']
inventory=[]
out=[]
for si,s in enumerate(limits):
    for gi,g in enumerate(groups):
        order=list(range(10));rng.shuffle(order)
        counts=collections.Counter()
        for b in order:
            name=next(r['original'] for r in nom if r['suite']==s and r['base']==b)
            ids=[i for i,v in enumerate(cats[s]) if v['category']==g and v['name'].startswith(name+'_')]
            inventory.append(dict(suite=s,base=b,category=g,total=len(ids),available=sum((s,i) not in excluded for i in ids)))
        for n in range(50):
            b=order[n%10]
            base=[r for r in nom if r['suite']==s and r['base']==b]
            name=base[0]['original']
            opts=[i for i,v in enumerate(cats[s]) if v['category']==g and v['name'].startswith(name+'_') and (s,i) not in excluded]
            if not opts:continue
            rng.shuffle(opts)
            i=min(opts,key=lambda z:counts[cats[s][z]['difficulty_level']])
            v=cats[s][i]; d=v['difficulty_level'];counts[d]+=1
            assert v['name']==suites[s].get_task(i).name and v['id']==i+1
            excluded.add((s,i))
            states=suites[s].get_task_init_states(i)
            ref=base[(gi*3+n//10)%10]
            j=ref['state'] if len(states)>ref['state'] else 0
            r=record(s,i,j,'ood',b,name,g,d,states[j])
            r['pair']=ref['key'] if r['initial_sha256']==ref['initial_sha256'] else None
            out.append(r)
assert len(out)==sum(min(5,r["available"]) for r in inventory) and len(set((r['suite'],r['task']) for r in out))==len(out)
def key(kind,seed=42):return f'step_{kind}_4_{seed}_B'
family=['direct','pod','qr','conditioned']
primary=['original','step_B_42']+[key(k) for k in family]
controls=[key('standard'),key('raw'),key('integrated_adaptive'),'gru_B_42','token_standard_4_42_B','token_qr_4_42_B']
seeds=[key(k,j) for j in (43,44) for k in family]
reg=registry()
for a in read(R/'tables/stage4_adaptive.csv'):
    if a['key'] not in reg:reg[a['key']]={k:a[k] for k in ['sha256','path','epoch','mae']}
mae={a['key']:a['mae'] for a in read(R/'tables/stage2b_prediction.csv') if a['target']=='expert'}
mae.update({a['key']:a['mae'] for a in read(R/'tables/stage4_conditioned.csv')})
heads={'original':dict(sha256=old['weights']['.runtime/hub/action_head--300000_checkpoint.pt'],seed=None,protocol='frozen')}
for k in primary[1:]+controls+seeds:
    a=reg[k]
    assert sha(R/a['path'])==a['sha256']
    heads[k]=dict(a,seed=int(k.split('_')[-1 if '_B_' in k else -2]),protocol='Expert B',mae=float(a.get('mae',mae.get(k))))
for p,h in old['weights'].items():
    m=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1<<23),b''):m.update(block)
    assert m.hexdigest()==h
def rounds(rows):
    bins=collections.defaultdict(list)
    for r in rows:bins[(r['suite'],r['base'])].append(r)
    for x in bins.values():rng.shuffle(x)
    result=[]
    while any(bins.values()):
        batch=[x.pop() for x in bins.values() if x];rng.shuffle(batch);result+=batch
    return result

primary.append(controls.pop(0))
plan=dict(inventory=inventory,previous_sha256=digest,weights=old['weights'],classification=sha(file),excluded=sorted(excluded-{(r['suite'],r['task']) for r in out}),
    selection='RNG 60629. Base suite/task order, shuffle indices >=10, first ten distinct state hashes excluding first ten. Plus seed reset, omit previous Plus IDs and reserve. Shuffle tasks per suite/category, cycle, 5 cycles per task. Shuffle variants, least represented official difficulty incl null. Matched nominal index (3*category+cycle)%10 where supported else zero. Pair only identical state bytes within base task. Round robin by base task. Evaluation only, no training.',
    primary=primary,controls=controls,seeds=seeds,heads=heads,categories=groups,nominal=rounds(nom),ood=sum([rounds([r for i,r in enumerate(out) if sum(q["suite"]==r["suite"] and q["base"]==r["base"] and q["category"]==r["category"] for q in out[:i])==j]) for j in range(5)],[]),
    protocol=dict(seed=7,env_seed=0,hz=20,wait=10,chunk=8,replan=8,render=256,crop=224,limits=limits,
      policy='frozen BF16 OFT, official action unnormalization, binary gripper, no residual, success iff LIBERO check_success before or at limit',settings='Stage 6 render optimizations, official per-task states, selected features held out'),
    analysis=dict(primary_pairs=[[primary[5],x] for x in primary[:5]],family='5 OOD adaptive contrasts, two-sided exact McNemar Holm 0.05. Other tests exploratory. Bootstrap 10000 matched scenes seed 60630, task cluster sensitivity. Compare MAE via Spearman among B seed42. Seeds repeated within scene.',budget='primary first, controls and extra seeds subject to availability, only matched panels, order by task rounds'))
save(M,plan)
with M.with_suffix('.sha256').open('x') as f:f.write(sha(M)+'  manifests/'+M.name+'\n')
print(sha(M),collections.Counter(r['category'] for r in out),sum(bool(r['pair']) for r in out))
