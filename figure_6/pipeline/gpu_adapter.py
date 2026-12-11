import torch


class GPUModel(torch.nn.Module):
    def __init__(self, inner, bf16):
        super().__init__()
        self.inner = inner.to("cuda")
        self.bf16 = bf16

    @staticmethod
    def move(v):
        if torch.is_tensor(v):
            return v.cuda()
        if isinstance(v, dict):
            return {k: GPUModel.move(x) for k, x in v.items()}
        return v

    def forward(self, *args, **kwargs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            y = self.inner(
                *[self.move(v) for v in args],
                **{k: self.move(v) for k, v in kwargs.items()}
            )
        return y.float().cpu()

    def state_dict(self, *a, **k):
        return self.inner.state_dict(*a, **k)

    def load_state_dict(self, *a, **k):
        return self.inner.load_state_dict(*a, **k)

    def _compute_distribution_loss(self, *a, **k):
        return self.inner._compute_distribution_loss(
            *[self.move(v) for v in a], **k
        ).cpu()


def enable(rt):
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False
    rt.model = GPUModel(rt.model, rt.name == "STATE")
    if rt.name == "PRnet":
        rt.adapter.model = rt.model
    for st in rt.opt.state.values():
        for k, v in st.items():
            if torch.is_tensor(v) and k != "step":
                st[k] = v.cuda()
    original_snapshot = rt.snapshot
    original_restore = rt.restore

    def snapshot():
        s = original_snapshot()
        s["cuda_rng"] = torch.cuda.get_rng_state()
        return s

    def restore(s):
        original_restore(s)
        torch.cuda.set_rng_state(s["cuda_rng"])

    rt.snapshot = snapshot
    rt.restore = restore
