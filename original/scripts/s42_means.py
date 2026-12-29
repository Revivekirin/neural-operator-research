from pathlib import Path
import csv,numpy as np
from collections import defaultdict
R=Path(__file__).resolve().parents[1]
D=R/'diagnostics/stage4_adaptive'
def read(name):
    with (R/'tables'/('stage4_adaptive'+name+'.csv')).open() as f:
        return {r['key']:r for r in csv.DictReader(f) if r.get('selected','1')=='1'}
r,g,o=map(read,['','_geometry','_oracle'])
groups=defaultdict(list)
for key,v in r.items():
    groups[(v['mode'],v['encoder'],v['rank_group'],v['decoder'])].append({**v,**g[key],**o.get(key,{})})
rows=[]
for group,vals in sorted(groups.items()):
    rec=dict(zip(('mode','encoder','rank_group','decoder'),group))
    rec['n']=len(vals)
    for metric in ('mae rmse oracle_rmse in_span_rmse condition sigma_min mean_max_angle projector_fro coeff_norm oracle_norm modulation warp_max_mean output_rank output_rank99 basis_rank basis_rank99 basis_participation shuffled_oracle_rmse shuffled_actual_rmse predicted_basis_oracle target_optimized_oracle predicted_magnitude target_optimized_magnitude params').split():
        a=[float(v[metric]) for v in vals if v.get(metric)]
        rec[metric]=np.mean(a) if a else ''
        if metric in ('mae','rmse'):
            rec[metric+'_sd']=np.std(a,ddof=1) if len(a)>1 else ''
    rows.append(rec)
with (D/'means.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
