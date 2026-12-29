import csv, os, sys, json, time, random, hashlib, fcntl
from pathlib import Path
from collections import defaultdict
from adapters.policy import Policy, ev, torch, np
import libero.libero as lib
from libero.libero import benchmark

R = Path(os.environ["AO_ROOT"])
sys.path[:0] = [str(R), str(R / "adapters")]
from models.s2 import restore
from s3_direct import Direct

from s6c_registry import E,plan,registry,sha,digest
import contextlib,io,functools
from s6_glass import install
bench=os.environ['BENCH']
assert str(Path('.runtime',bench).resolve()) in str(Path(lib.__file__).resolve())
if bench=='plus':install()

@functools.lru_cache(None)
def suite_for(suite):
    with contextlib.redirect_stdout(io.StringIO()):
        return benchmark.get_benchmark(suite)()


def load(k):
    info=registry()[k]
    path=R/info['path']
    assert sha(path)==info['sha256']
    if 'stage2b' in str(path):
        net=restore(path)
    elif 'stage4_adaptive' in str(path):
        from models.adaptive_operator import load_head
        net=load_head(path)
    elif 'stage4_conditioned' in str(path):
        from models.conditioned_operator import load_head
        net=load_head(path)
    else:
        from s6_extension import load_extension
        net=load_extension(path)
    return net.eval().requires_grad_(False)


def episode(r, k, path):
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    suite = r["suite"]
    s = suite_for(suite)
    p.suite(suite)
    task = s.get_task(int(r["task"]))
    assert (
        task.name == r["name"]
        and task.language == r["instruction"]
        and sha(Path(".runtime",bench,"libero/libero/bddl_files",suite,task.name.split("_view_")[0]+".bddl"))==r["bddl_sha256"]
    )
    e, text = ev.get_libero_env(task, "openvla", 256)
    initial = s.get_task_init_states(int(r["task"]))[r["state"]].copy()
    assert hashlib.sha256(initial.tobytes()).hexdigest()==r['initial_sha256']
    assert text==r['instruction']
    e.reset()
    o = e.set_init_state(initial.copy())
    b = e.env
    assert (
        b.control_freq == 20
        and p.cfg.num_steps_wait == 10
        and p.cfg.num_open_loop_steps == 8
    )
    d = defaultdict(list)

    def log(**kw):
        for name, v in kw.items():
            d[name].append(np.copy(v))

    cams = {
        name: ob._sensor
        for name, ob in b._observables.items()
        if name.endswith("_image")
    }
    assert set(cams) == {"agentview_image", "robot0_eye_in_hand_image"}

    def skip(cache):
        return blank

    blank = np.zeros((256, 256, 3), np.uint8)
    skip.__modality__ = "image"

    def advance(cmd, render):
        for name, sensor in cams.items():
            b._observables[name]._sensor = (
                sensor if render or os.getenv("FULL_RGB") else skip
            )
        # Zoom and Gaussian blur are deterministic. Their skipped outputs are never consumed.
        noise=getattr(e,"noise",0)
        if not render and 11<=noise<=30 and not os.getenv('FULL_RGB'):
            e.noise=0
        try:
            out, _, done, _ = e.step(cmd.tolist())
        finally:
            e.noise=noise
        assert bool(done) == bool(e.check_success())
        return out, bool(done)

    def joints():return b.sim.data.qpos[b.robots[0]._ref_joint_pos_indexes].copy()
    log(reset_joint=joints(),reset_tcp=o["robot0_eef_pos"],reset_quat=o["robot0_eef_quat"])
    for i in range(10):
        o, done = advance(np.array([0.0] * 6 + [-1.0]), i == 9)
        assert not done
    post = e.get_sim_state().copy()
    names = list(b.objects_dict)
    goals = b.parsed_problem["goal_state"]

    def capture():
        log(
            joint=joints(),contacts=b.sim.data.ncon,
            tcp=o["robot0_eef_pos"],
            quat=o["robot0_eef_quat"],
            fingers=o["robot0_gripper_qpos"],
            goal=[bool(b._eval_predicate(g)) for g in goals],
            grasp=[
                b._check_grasp(b.robots[0].gripper, b.objects_dict[n].contact_geoms)
                for n in names
            ],
        )

    capture()
    def reject_original(module, args):
        raise RuntimeError("Original L1 called during replacement rollout")

    guard = None
    if k != "original":
        guard = p.head.model.register_forward_pre_hook(reject_original)
    adapter = Direct(heads[k])
    horizon = ev.TASK_MAX_STEPS[suite]
    assert horizon==r["horizon"]
    start = time.monotonic()
    for t in range(horizon):
        if t % interval == 0:
            assert all(np.ptp(o[c]) > 0 for c in cams)
            raw, commands = adapter.query(p, ev, o, text)
            log(boundary=t, decoded=raw, planned=commands)
        cmd = commands[t % interval]
        o, done = advance(cmd, (t + 1) % interval == 0)
        log(sent=cmd)
        capture()
        if done:
            break
    e.close()
    elapsed = time.monotonic() - start
    if guard is not None:
        guard.remove()
    model=heads[k]
    extra=adapter.diagnostics({k:model})
    np.testing.assert_array_equal(extra["normalized"],extra.pop("matched")[0])
    picks=sorted({0,len(adapter.tokens)//2})
    extra['hidden_index']=picks
    extra['hidden_bf16']=torch.cat([adapter.tokens[i] for i in picks]).view(torch.int16).cpu().numpy()
    if hasattr(model,'coeff') and hasattr(model,'T'):
        with torch.inference_mode():
            for h in adapter.tokens:
                out=model.predict_action(h)
                torch.testing.assert_close(model.T@model.coeff,out[..., :model.coeff.size(-1)],atol=1e-5,rtol=0)
                log(basis=model.T.reshape(8,-1).float().cpu().numpy(),
                    coefficients=model.coeff[0].float().cpu().numpy())
    
    np.testing.assert_allclose(
        p.v._unnormalize_actions(extra["normalized"], p.cfg.unnorm_key),
        d["decoded"],
        atol=1e-7,
        rtol=0,
    )
    meta = dict(
        model=k,manifest=digest,interval=interval,panel=r['panel'],category=r['category'],
        checkpoint=registry()[k]['sha256'] if k!='original' else plan['weights']['.runtime/hub/action_head--300000_checkpoint.pt'],
        key=r["key"],
        suite=suite,
        task=task.name,
        instruction=text,
        unnorm=p.cfg.unnorm_key,
        objects=names,
        goals=goals,
        success=done,
        steps=t + 1,
        seconds=elapsed,
        peak=torch.cuda.max_memory_reserved(),gpu=os.environ["GPU"],
        horizon=horizon,
    )
    with path.with_suffix(".part").open("wb") as f:
        np.savez(f, meta=json.dumps(meta), initial=initial, post=post, **d, **extra)
    path.with_suffix(".part").replace(path)
    print(k, r["key"], done, t + 1, round(elapsed, 2))


p=Policy()
p.head.model._forward_hooks.clear()
heads={'original':p.head}
interval=8
panel='nominal' if bench=='base' else 'ood'
import traceback
group=os.getenv('PANEL6C','primary')
selected=plan['controls']+plan['seeds'] if group=='additional' else plan[group]
for r in plan[panel][:int(os.getenv('LIMIT6C','2000'))]:
    for k in selected:
        path=E/'episodes'/f"{k}__{r['key']}__8.npz"
        if path.exists():continue
        with (E/'locks'/path.stem).open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if path.exists():continue
            if k not in heads:heads[k]=load(k)
            episode(r,k,path)
