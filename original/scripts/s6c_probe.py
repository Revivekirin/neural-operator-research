from libero.libero import benchmark
import json,os,torch
from pathlib import Path
import numpy as np
s='libero_spatial'
suite=benchmark.get_benchmark(s)()
v=json.load(open('.runtime/plus/libero/libero/benchmark/task_classification.json'))[s]
for g in sorted({q['category'] for q in v}):
 i=next(i for i,q in enumerate(v) if q['category']==g)
 t=suite.get_task(i); x=np.array(suite.get_task_init_states(i))
 print(g,t.name,x.shape,len(np.unique(x,axis=0)),x[0,:8])
