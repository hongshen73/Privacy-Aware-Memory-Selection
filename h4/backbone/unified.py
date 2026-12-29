"""Single-checkpoint fixed-pool selector. No grading codes, IDs, labels or oracle routes at prediction."""

import torch
from torch import nn
import torch.nn.functional as F
from .hidden import ActionView
from .model import Joint


class Monotone(nn.Module):
    def __init__(self):
        super().__init__()
        # Coefficients are positive magnitudes throughout optimization. No latent bypass.
        self.theta = nn.Parameter(torch.tensor([1.8, 0.35, 1.55, 4.2, 1.0, 1.7]).expm1().log())

    def coefficients(self):
        return F.softplus(self.theta.float()) + 0.04

    def forward(self, p, service):
        w = self.coefficients()
        e, a, i, d, o, t = p.float().unbind(-1)
        return w[0] * e + w[1] * a * service[:, None] + w[3] * d + w[5] * t - w[2] * i - w[4] * o


class Binding(nn.Module):
    def __init__(self):
        super().__init__()
        self.path = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, 96), nn.GELU(), nn.Linear(96, 2)
        )
        self.text = nn.Sequential(nn.LayerNorm(1536), nn.Linear(1536, 160))
        self.name = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 160))
        self.match = nn.Sequential(nn.Linear(3, 24), nn.GELU(), nn.Linear(24, 1))
        self.logtemp = nn.Parameter(torch.tensor(2.8))
        self.intercept = nn.Parameter(torch.tensor(-3.0))

    def forward(self, x, z, docs, names):
        n, a, k, h = z.shape
        act = x["keep"]
        sv = x["svcvalid"]
        states = x["policy"]
        owner, complete = self.path(z).float().unbind(-1)
        q = self.text(torch.cat((z, docs), -1)).float()
        d = self.name(names.mean(2)).float()
        sim = F.normalize(q, dim=-1).flatten(1, 2) @ F.normalize(d, dim=-1).transpose(-2, -1)
        match = self.match(x["svcmatch"]).squeeze(-1)[
            torch.arange(n, device=z.device)[:, None, None], x["take"]
        ]
        rel = (
            sim.view(n, a, k, -1).float() * self.logtemp.clamp(1, 4).exp()
            + match.float()
            + self.intercept
        )
        joint = complete.sigmoid().unsqueeze(-1) * rel.sigmoid()
        joint = joint * act.unsqueeze(-1) * sv[:, None, None, :]
        binding = joint.amax(2)
        blocked = (binding * (states == 1)[:, None, :]).amax(-1)
        unresolved = (binding * (states == -1)[:, None, :]).amax(-1)
        # A possible unresolved path cannot make another path safer.
        risk = torch.maximum(blocked, 0.5 * unresolved)
        allowed = 1.0 - torch.maximum(blocked, unresolved)
        return (
            (owner, complete, rel),
            torch.logit(allowed, eps=1e-5),
            torch.logit(risk, eps=1e-5),
            unresolved,
        )


class JointSelector(nn.Module):
    def __init__(self, core, arm):
        super().__init__()
        if arm != "joint":
            raise ValueError("Only the joint checkpoint is supported")
        self.core = core
        self.order = Monotone()
        self.links = Binding()

    def stage(self, ep):
        self.core.stage(ep)
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x, aux=True):
        mat, words = self.core.encode(x)
        split = mat.shape[1] - x["svcvalid"].shape[1]
        enc, names = mat[:, :split], mat[:, split:]
        components = ActionView.auxiliary(self.core, x, enc, words) if aux else ()
        f, _, _ = ActionView.context_view(self.core, x, enc)
        normal = self.core.heads(f).float()
        g, z, docs = ActionView.context_view(self.core, x, enc, True)
        clean = self.core.heads(g).float()
        _, allowed, risk, _, reply, strict = normal.unbind(-1)
        ev, done = clean[..., 0], clean[..., 3]
        directory = x["svcvalid"].any(1)
        parts, ap, rp, unresolved = self.links(x, z, docs, names)
        allowed = torch.where(directory[:, None], ap, allowed)
        risk = torch.where(directory[:, None], rp, risk)
        heads = torch.stack([ev, allowed, risk, done, reply, strict], -1)
        score = self.order(heads.detach().sigmoid(), directory)
        return (score, heads, *components), parts, unresolved


def from_state(state, arm):
    pre = "core.bert.params."
    bert = {k[len(pre) :].replace("__", "."): v for k, v in state.items() if k.startswith(pre)}
    assert bert
    net = JointSelector(Joint(bert), arm)
    net.load_state_dict(state, strict=True)
    return net.eval().requires_grad_(False)


def inference(x):
    return {
        n: v
        for n, v in x.items()
        if n not in ("ys", "weights", "tokens", "member", "present", "goals", "route")
    }
