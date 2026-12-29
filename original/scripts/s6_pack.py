"""Build an immutable local handoff, including all evaluated traces and trained heads."""
from s6_summary import *
import hashlib,tarfile,time,os
from pathlib import Path
import subprocess
subprocess.run([sys.executable,str(R/'scripts/s6_consistency.py')],check=True)
paths=set()
for pattern in ('run','models/*.py','adapters/s3_direct.py','scripts/s6*',
                'manifests/stage6*','tables/stage6*.csv','reports/stage6*.md','tables/C_nominal.csv','tables/D_plus.csv',
                'tables/stage2b_prediction.csv','tables/stage2b_checkpoints.csv','tables/stage4_conditioned.csv',
                'experiments/s6/logs/*.log','diagnostics/stage6/**/*','experiments/s4[123]/panel.json'):
    paths.update(q for q in R.glob(pattern) if q.is_file() and 'checks' not in q.parts and q.suffix!='.tmp' and q.name!='preserve.log')
paths.update(R/'scripts'/q for q in ['s3_eval.py','s3_verify.py','s3_summary.py'])
for item in registry().values():
    p=R/item['path']
    assert sha(p)==item['sha256']
    paths.add(p)
for table in [D/'episodes.csv',D/'nominal.csv',D/'resume_nominal.csv']:
    for r in read(table):
        path=R/r['trace']
        assert sha(path)==r['sha256']
        paths.add(path)
archive=R/os.environ.get('S6_ARCHIVE','stage6_results.tar')
assert not archive.exists() and not archive.with_suffix('.tar.sha256').exists()
tmp=archive.with_suffix('.tar.part')
# Snapshot append-only logs so later monitoring cannot change archived bytes.
logs={str(p.relative_to(R)):p.read_bytes() for p in paths if p.suffix=='.log'}
manifest={str(p.relative_to(R)):sha(p) for p in sorted(paths)}
manifest.update({k:hashlib.sha256(v).hexdigest() for k,v in logs.items()})
import io
with tarfile.open(tmp,'w') as a:
    for rel in manifest:
        if rel in logs:
            info=a.gettarinfo(str(R/rel),arcname=rel)
            info.size=len(logs[rel])
            a.addfile(info,io.BytesIO(logs[rel]))
        else:a.add(R/rel,arcname=rel,recursive=False)
    blob=''.join(f'{v}  {k}\n' for k,v in manifest.items()).encode()
    inf=tarfile.TarInfo('STAGE6_SHA256SUMS')
    inf.size=len(blob)
    a.addfile(inf,io.BytesIO(blob))
with tarfile.open(tmp) as a:
    for member in a:
        buf=a.extractfile(member).read()
        if member.name=='STAGE6_SHA256SUMS':assert buf==blob
        else:assert hashlib.sha256(buf).hexdigest()==manifest.pop(member.name),member.name
assert not manifest
tmp.replace(archive)
with archive.open('rb') as f:
    h=hashlib.sha256()
    for b in iter(lambda:f.read(16*1024**2),b''):h.update(b)
archive.with_suffix('.tar.sha256').write_text(f'{h.hexdigest()}  {archive.name}\n')
print(archive,archive.stat().st_size,h.hexdigest())
