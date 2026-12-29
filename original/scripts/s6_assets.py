"""Verify the source assets without reading pilot outcome fields."""
from s6_registry import R,D,plan,registry,sha
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor

L=R.parent/'libero_operator_analysis'
P=L/'.runtime/plus/libero/libero'
files={L/k:v for k,v in plan['weights'].items()}
files.update({L/r['source']:r['source_sha256'] for r in plan['pilot']})
files.update({R/r['path']:r['sha256'] for r in registry().values()})
files[P/'benchmark/task_classification.json']=plan['classification_sha256']
for r in plan['pilot']+plan['confirm']+plan['reserve']:
    files[P/'bddl_files'/r['suite']/(r['name'].split('_view_')[0]+'.bddl')]=r['bddl_sha256']


def verify(pair):
    path,ref=pair
    h=sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
    assert h.hexdigest()==ref,path
    return ref+'  '+str(path.relative_to(R.parent))


with ThreadPoolExecutor(4) as pool:
    lines=list(pool.map(verify,files.items()))
(D/'sources.sha256').write_text('\n'.join(lines)+'\n')
print(len(lines),'verified')
