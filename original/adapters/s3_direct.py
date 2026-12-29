"""Only the selected decoder runs inside a policy query."""

import torch, time, numpy as np


class Direct:
    def __init__(self, head):
        self.head = head
        self.tokens = []
        self.outputs = []
        self.elapsed = []
        self.wall = []

    @torch.inference_mode()
    def predict_action(self, actions_hidden_states):
        h = actions_hidden_states
        assert h.shape == (1, 56, 4096) and h.dtype == torch.bfloat16
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        y = self.head.predict_action(h)
        end.record()
        assert y.shape == (1, 8, 7)
        self.tokens.append(h.clone())
        self.outputs.append(y)
        self.elapsed.append((start, end))
        return y

    @torch.inference_mode()
    def query(self, p, ev, o, text):
        n = len(self.tokens)
        torch.cuda.synchronize()
        begin = time.perf_counter()
        obs, _ = ev.prepare_observation(o, 224)
        x = np.asarray(
            ev.get_action(
                p.cfg,
                p.v,
                obs,
                text,
                processor=p.proc,
                action_head=self,
                proprio_projector=p.proj,
            )
        )
        plan = np.stack([ev.process_action(a.copy(), "openvla") for a in x])
        torch.cuda.synchronize()
        self.wall.append(1000 * (time.perf_counter() - begin))
        assert (
            len(self.tokens) == n + 1
            and plan.shape == (8, 7)
            and np.isfinite(plan).all()
        )
        return x, plan

    @torch.inference_mode()
    def diagnostics(self, heads):
        # Shadow execution starts only after the simulator episode is over.
        ys = torch.stack(
            [
                torch.cat([model.predict_action(h) for h in self.tokens]).float()
                for model in heads.values()
            ]
        )
        return dict(
            matched=ys.cpu().numpy(),
            normalized=torch.cat(self.outputs).float().cpu().numpy(),
            head_ms=[s.elapsed_time(e) for s, e in self.elapsed],
            query_ms=self.wall,
            heads=list(heads),
        )
