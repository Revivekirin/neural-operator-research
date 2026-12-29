from s42_panel import C,E,R,refs,old,new,sha,json
from s3_verify import cases,verify
from s3_summary import phase
import numpy as np
import csv


def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(path):
    with np.load(path) as f:
        z=dict(f)
    z['meta']=json.loads(str(z['meta']))
    return z


prior=R/'experiments/s3_repeat'
hashes={line.split()[1]:line.split()[0] for line in (prior/'traces.sha256').read_text().splitlines()}
models=json.loads((E/'panel.json').read_text())
models.update({r['key']:r['sha256'] for r in csv.DictReader((R/'tables/stage2b_checkpoints.csv').open()) if r['key'] in refs})
out=[]
summary=[]
models.update(json.loads((R/'experiments/s41/panel.json').read_text()))
prev=R/'experiments/s41'
hashes.update({r['trace']:r['sha256'] for r in csv.DictReader((R/'diagnostics/stage4_conditioned/episodes.csv').open())})
for k in refs+old+new:
    if k in new:
        assert models[k]==sha(C/k/'best.pt')
    h,q=[],[]
    for r in cases:
        path=(prior if k in refs else prev if k in old else E)/'episodes'/(k+'__'+r['key']+'.npz')
        digest=sha(path)
        if k in refs+old:
            assert digest==hashes[str(path.relative_to(R))]
        z=read(path)
        err=verify(z,r,k)
        ref=read(prior/'episodes'/('original__'+r['key']+'.npz'))
        refidx=list(z['heads']).index('original')
        np.testing.assert_array_equal(z['initial'],ref['initial'])
        np.testing.assert_allclose(z['post'],ref['post'],atol=1e-9,rtol=0)
        assert z['meta']['instruction']==ref['meta']['instruction']
        np.testing.assert_allclose(z['matched'][refidx,0],ref['normalized'][0],atol=1e-6,rtol=0)
        h.extend(z['head_ms'])
        q.extend(z['query_ms'])
        out.append(dict(model=k,scene=r['key'],source='stage3_repeat' if k in refs else 'stage4_1' if k in old else 'stage4_2',
            success=z['meta']['success'],original=ref['meta']['success'],phase=phase(z),
            steps=len(z['sent']),queries=len(z['boundary']),max_decode_error=err,
            trace=str(path.relative_to(R)),sha256=digest))
    group=out[-20:]
    summary.append(dict(model=k,source=group[0]['source'],success=sum(r['success'] for r in group),
        episodes=len(group),retained=sum(r['success'] and r['original'] for r in group),
        gained=sum(r['success'] and not r['original'] for r in group),
        queries=len(q),head_ms=np.median(h),query_ms=np.median(q),
        max_decode_error=max(r['max_decode_error'] for r in group),
        failures='|'.join(r['scene'] for r in group if not r['success']),
        checkpoint_sha256=models.get(k,'')))
write(R/'tables/stage4_adaptive_rollouts.csv',summary)
write(R/'diagnostics/stage4_adaptive/episodes.csv',out)
print(len(out),sum(len_['queries'] for len_ in summary))
