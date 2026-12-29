"""Lightweight status without reading experimental outcomes or modifying claims."""
from s6_registry import E,R,D
from collections import Counter
import time,csv
import fcntl
from pathlib import Path


def live(lock):
    with lock.open('rb') as f:
        try: fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:return True
    return False


def progress(root,name):
    rows=list(csv.DictReader(name.open()))
    files=list((root/'episodes').glob('*.npz'))
    recent=sum(time.time()-p.stat().st_mtime<120 for p in files)
    active=[l for l in (root/'locks').iterdir() if live(l)]
    done={str(p.relative_to(R)) for p in files}
    missing=Counter(r.get('group','base') for r in rows if r['trace'] not in done)
    print(root.name,'saved',len(files),'of',len(rows),'active',len(active),'last120s',recent,
          'ETA minutes',round(2*sum(missing.values())/recent,1) if recent else None,'left',dict(missing))


if __name__=='__main__':
    progress(E,R/'tables/stage6_resume_registry.csv')
    progress(E/'nominal',D/'resume_nominal.csv')
