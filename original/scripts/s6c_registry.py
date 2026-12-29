from s6_registry import R,sha,json
E=R/'experiments/s6c'
D=R/'diagnostics/stage6c'
M=R/'manifests/stage6c_evaluation.json'
digest=sha(M)
assert digest==M.with_suffix('.sha256').read_text().split()[0]
plan=json.loads(M.read_text())
def registry():return plan['heads']
if __name__=='__main__':
 import time
 print([q for q in plan['inventory'] if q['available']<5])
 for g in ['primary','controls','seeds']:
    for panel in ('nominal','ood'):
        t=[p.stat().st_mtime for p in (E/'episodes').glob('*__'+panel+'_*.npz') if p.name.split('__')[0] in plan[g]]
        print(g,panel,len(t),len(plan[panel])*len(plan[g]),'last120',sum(x>time.time()-120 for x in t))
