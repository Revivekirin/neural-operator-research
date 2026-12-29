from s6c_registry import *
from pathlib import Path
import pandas as pd,hashlib,tarfile,io,os
df=pd.read_csv(D/'episodes.csv')
assert len(df)==len(list((E/'episodes').glob('*.npz')))
assert not df.duplicated(['model','key']).any()
for panel in ['nominal','ood']:
 d=pd.read_csv(R/f'tables/stage6c_{panel}.csv')
 for a in d.itertuples():
    b=df[(df.model==a.model)&(df.panel==panel)]
    assert len(b)==a.n and b.success.sum()==a.success
pairs=pd.read_csv(R/'tables/stage6c_paired_outcomes.csv')
assert (pairs.left_success-pairs.right_success==pairs.difference).all()
for k,h in registry().items():
 if 'path' in h:assert sha(R/h['path'])==h['sha256']
for f in ['s6_registry.py','s6_check.py','s3_verify.py','s3_summary.py','s6_extension.py','s6_glass.py']:
 assert (R/'scripts'/f).exists()
paths=set()
for pattern in ['run','scripts/s6c*','scripts/s6_*.py','scripts/s3_*.py','models/*.py','adapters/*.py','datasets/stage1b.py','manifests/stage6*','manifests/s1b_v1/validation.json','tables/stage6*.csv','tables/stage4_adaptive*.csv','tables/stage4_conditioned.csv','tables/stage2b_prediction.csv','tables/C_nominal.csv','reports/stage6c*.md','figures/stage6c/**/*','diagnostics/stage6c/**/*','diagnostics/stage6/registered*.json','diagnostics/stage6/runtime_source/**/*','experiments/s6c/logs/*.log']:
 paths.update(q for q in R.glob(pattern) if q.is_file() and q.suffix not in ['.lock','.tmp'] and 'checks' not in q.parts)
paths.update(R/h['path'] for h in registry().values() if 'path' in h)
traces=dict(zip(df.trace,df.sha256))
paths.update(R/q for q in traces)
out=R/os.environ.get('ARCHIVE6C',f'stage6c_{len(df)}.tar')
assert not out.exists()
tmp=out.with_suffix('.part')
manifest={}
with tarfile.open(tmp,'w') as t:
 for p in sorted(paths):
    k=str(p.relative_to(R));blob=p.read_bytes();h=hashlib.sha256(blob).hexdigest()
    assert k not in traces or traces[k]==h
    info=tarfile.TarInfo(k);info.size=len(blob);info.mode=p.stat().st_mode&0o777
    t.addfile(info,io.BytesIO(blob));manifest[k]=h
 sums=''.join(f'{v}  {k}\n' for k,v in manifest.items()).encode()
 info=tarfile.TarInfo('SHA256SUMS');info.size=len(sums);t.addfile(info,io.BytesIO(sums))
with tarfile.open(tmp) as t:
 for q in t:
    data=t.extractfile(q).read()
    if q.name=='SHA256SUMS':assert data==sums
    else:assert hashlib.sha256(data).hexdigest()==manifest.pop(q.name),q.name
assert not manifest
tmp.replace(out)
h=hashlib.sha256()
with out.open('rb') as f:
 for block in iter(lambda:f.read(1<<24),b''):h.update(block)
out.with_suffix('.tar.sha256').write_text(h.hexdigest()+'  '+out.name+'\n')
print('Verified',len(df),out,h.hexdigest())
