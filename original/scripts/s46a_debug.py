from s46a_collect import *
sid=29
root=D/'s29'
e,_=setup(sid,20)
b=e.env
x=dict(np.load(root/'close.npz'))
u=np.load(root/'source.npz')['command'][75:83]
base=baseline(e,dict(target_body=b.obj_body_id[b.obj_of_interest[0]],target_geoms=[b.sim.model._model.geom(g).id for g in b.objects_dict[b.obj_of_interest[0]].contact_geoms]))
def probe():
 restore(b,x);e.step(u[0].tolist())
 print('err',np.max(np.abs(state(b)-x['next_integration'])))
probe()
m=b.sim.model._model
fields={k:getattr(m,k).copy() for k in dir(m) if isinstance(getattr(m,k),np.ndarray)}
params(b,'mass',base);params(b,'nominal',base)
print('changed',[(k,np.max(abs(v-getattr(m,k)))) for k,v in fields.items() if not np.array_equal(v,getattr(m,k))])
probe();e.close()
