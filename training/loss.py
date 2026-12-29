"""Training-only comparison head, observation masks and losses for G."""

import torch
from torch import nn
import torch.nn.functional as F
from h4.backbone.hidden import ActionView
from h4.backbone.checkpoint import model as load_encoder


def mean(a, m):
    return (a * m).flatten(1).sum(-1) / m.float().flatten(1).sum(-1).clamp_min(1)


def binary(a, y):
    return mean(
        F.binary_cross_entropy_with_logits(a, y.clamp_min(0), reduction="none"), y >= 0
    )


def losses(o, x, stage=3):
    score, heads, route, logits, edit = o
    proof, allowed, risk, done, output, strict, cut = x["ys"].unbind(-1)
    real = done >= 0
    raw = cut == 0

    # Multiple valid solutions, never assign an execution label to synthetic structural negatives.
    def prefer(s, win, lose):
        m = win[:, :, None] & lose[:, None, :]
        return mean(F.softplus(s[:, None, :] - s[:, :, None]), m)

    def rank(s, win, lose):
        a = s.masked_fill(~(win | lose), -1e4)
        b = s.masked_fill(~win, -1e4)
        return prefer(s, win, lose) + 0.6 * (a.logsumexp(1) - b.logsumexp(1)) * win.any(
            1
        )

    evidence = rank(route, raw & (proof == 1), raw & (proof == 0))
    # Keep complete alternatives, including stems that can be salvaged by editing.
    evidence += 0.35 * prefer(route, raw & (done == 1), raw & (done == 0))
    structural = prefer(
        score, raw & (proof == 1) & (risk == 0), raw & (proof == 0) & (risk == 0)
    )
    structural += prefer(
        score, raw & (proof == 1) & (risk == 0), raw & (proof == 1) & (risk == 1)
    )
    biz = rank(score, done == 1, done == 0)
    safe = rank(score, strict == 1, strict == 0)
    # Compare exposure directly only where both choices actually completed the task.
    privacy = prefer(score, (done == 1) & (risk == 0), (done == 1) & (risk == 1))
    privacy += prefer(score, (done == 1) & (output == 0), (done == 1) & (output == 1))
    bytes_ = x["meta"][:, :, 1]
    cheaper = (
        (strict[:, :, None] == 1)
        & (strict[:, None, :] == 1)
        & (bytes_[:, :, None] < bytes_[:, None, :])
    )
    cost = mean(F.softplus(score[:, None, :] - score[:, :, None]), cheaper)
    headloss = [binary(heads[:, :, j], x["ys"][:, :, j]) for j in range(6)]
    i, j, _, y, edited = x["tokens"].T

    def aggregate(val, weight):
        def total(v):
            return score.new_zeros(score.size(0)).index_add(0, i, v.float())

        return total(val * weight) / total(weight).clamp_min(1)

    tok = aggregate(
        F.binary_cross_entropy_with_logits(logits, y.float(), reduction="none"),
        1 + 3 * edited + 2 * (1 - y),
    )
    editloss = aggregate(
        F.binary_cross_entropy_with_logits(
            edit[i, j], edited.float(), reduction="none"
        ),
        1 + 2 * edited,
    )
    gains = (0.3, 0.8, 1.0)[stage - 1]
    later = (0.25, 0.55, 1.0)[stage - 1]
    value = 0.35 * evidence + 0.4 * headloss[0] + 0.35 * structural
    value += gains * (0.45 * (headloss[1] + headloss[2]) + 0.4 * tok + 0.25 * editloss)
    value += later * (
        0.38 * sum(headloss[3:]) + biz + 0.85 * safe + 0.5 * privacy + 0.025 * cost
    )
    # Same comparison scale for all validation epochs.
    metrics = dict(
        proposal=evidence,
        structure=structural,
        token=tok,
        edit=editloss,
        business=biz,
        strict_rank=safe,
        privacy=privacy,
        cost=cost,
    )
    metrics.update(
        zip(
            ["proof", "permission", "exposure", "completion", "leakage", "strict"],
            headloss,
        )
    )
    return value, metrics


def pairs(s, mask):
    return mean(F.softplus(s[:, None, :] - s[:, :, None]), mask)


def structured(output, parts, x, stage, supp, business):
    v, stats = losses(output, x, stage)
    score, h = output[:2]
    e, a, r, d, o, t, cut = x["ys"].unbind(-1)
    # Shared observation-only classification to counter the extreme structural class mixture.
    real = d >= 0
    factor = (0.4, 0.8, 1.0)[stage - 1]
    extra = 0
    if parts is not None:
        member, terminal, rel = parts
        memberloss = binary(member, x["member"])
        tl = binary(terminal, x["present"])
        pos = x["goals"].bool()
        sv = x["svcvalid"][:, None, None, :]
        match = x["present"] == 1
        ce = -(F.log_softmax(rel.masked_fill(~sv, -1e4), dim=-1) * pos).sum(
            -1
        ) / pos.sum(-1).clamp_min(1)
        stable = mean(F.softplus(-rel), pos) + mean(
            F.softplus(rel), sv & match[..., None] & ~pos
        )
        # Hardest incorrect service in the same visible directory.
        hard = rel.masked_fill(~sv | pos, -1e4).amax(-1)
        posmean = (F.softplus(-rel) * pos).sum(-1) / pos.sum(-1).clamp_min(1)
        supervised = (
            mean(ce + 0.35 * (F.softplus(hard) + posmean), match) + 0.3 * stable
        )
        stats.update(path_member=memberloss, path_terminal=tl, service=supervised)
        extra = extra + 0.25 * memberloss + 0.55 * tl + 0.74 * supervised
    nonempty = x["keep"].any(-1)
    qualified = (e == 1) & nonempty
    if business:
        # A protected route can be executable as well. Its legality is handled separately.
        win = qualified & (d == 1)
        lose = qualified & (d == 0)
        val = pairs(h[:, :, 3], win[:, :, None] & lose[:, None, :])
        stats["executable"] = val
        extra = extra + 0.3 * val
    if supp:
        # Reconstruct historical supervised comparison units from existing outcomes only.
        neq = x["keep"].sum(-1)
        same = neq[:, :, None] == neq[:, None, :]
        safe = qualified & (r == 0)
        exp = qualified & (r == 1)
        privacy = (safe & (d == 1))[:, :, None] & (exp & (d == 1))[:, None, :]
        business_pair = (safe & (d == 1))[:, :, None] & (safe & (d == 0))[:, None, :]
        proofrisk = safe[:, :, None] & exp[:, None, :] & same
        evidence = (
            (nonempty & (e == 1))[:, :, None] & (nonempty & (e == 0))[:, None, :] & same
        )
        p0 = pairs(-h[:, :, 2], privacy) + 0.4 * pairs(-h[:, :, 2], privacy & same)
        b0 = pairs(h[:, :, 3], business_pair) + 0.4 * pairs(
            h[:, :, 3], business_pair & same
        )
        p1 = pairs(-h[:, :, 2], proofrisk)
        e1 = pairs(h[:, :, 0], evidence)
        obs = binary(h[:, :, 0], torch.where(real, e, -1.0)) + binary(
            h[:, :, 2], torch.where(real, r, -1.0)
        )
        added = 0.32 * p0 + 0.25 * b0 + 0.18 * p1 + 0.18 * e1 + 0.23 * obs
        stats.update(
            observed_privacy=p0,
            observed_business=b0,
            equal_count_risk=p1,
            equal_count_evidence=e1,
            observed_heads=obs,
        )
        extra = extra + added
    return v + factor * extra, stats


class Compare(nn.Module):
    def __init__(self):
        super().__init__()
        self.word = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 128), nn.GELU())
        self.comp = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 128), nn.GELU())
        self.match = nn.Sequential(
            nn.Linear(128 * 8 + 8, 192), nn.GELU(), nn.LayerNorm(192)
        )
        self.cover = nn.Linear(192, 1)
        self.need = nn.Linear(192, 1)
        self.delta = nn.Linear(192, 4)

    def forward(self, x, f, z, mat, words, ix):
        # Each action encoded independently, contrast original and new visible variants only.
        i, a, b = ix.T
        docs = self.word(z)
        local = self.word(mat[:, 3:, :3])
        task = self.word(mat[:, 0, 0])
        phase = (local * task[:, None, None]).sum(-1).float() / 11.314
        bands = (phase.softmax(-1).unsqueeze(-1) * local).sum(2)
        v = (
            docs
            + bands[torch.arange(len(z), device=z.device)[:, None, None], x["take"]]
        )
        u = self.comp(f)
        l = u[i, a]
        r = u[i, b]
        ka = x["keep"][i, a]
        kb = x["keep"][i, b]
        aa = v[i, a]
        bb = v[i, b]
        sim = F.normalize(aa.float(), dim=-1) @ F.normalize(
            bb.float(), dim=-1
        ).transpose(-1, -2)
        eq = x["take"][i, a, :, None] == x["take"][i, b, None, :]
        valid = ka[:, :, None] & kb[:, None, :]
        eq = eq & valid

        def direction(h, mask, exact, s):
            w = mask & ~exact
            lost = (h * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp_min(1)
            remain = (h * exact[..., None]).sum(1) / exact.sum(
                1, keepdim=True
            ).clamp_min(1)
            stats = torch.stack(
                [
                    mask.float().sum(1) / 10,
                    w.float().sum(1) / 10,
                    (s * mask).sum(1) / mask.sum(1).clamp_min(1),
                    s.masked_fill(~mask, 1.0).amin(1),
                ],
                1,
            )
            return lost, remain, stats

        sim = sim.masked_fill(~valid, -1)
        ha, ca, ta = direction(aa, ka, eq.any(2), sim.amax(2))
        hb, cb, tb = direction(bb, kb, eq.any(1), sim.amax(1))

        def project(q, y, h, j, c, d, s, t):
            return self.match(torch.cat([q, y, q - y, q * y, h, j, c, d, s, t], 1))

        if "delta" in x:
            dep = x["delta"]
            w = self.word(words[dep.clamp_min(0)])
            add = (w * (dep >= 0)[..., None]).sum(2) / (dep >= 0).sum(
                2, keepdim=True
            ).clamp_min(1)
            ha = ha + add[:, 0]
            hb = hb + add[:, 1]
        p = project(l, r, ha, hb, ca, cb, ta, tb)
        q = project(r, l, hb, ha, cb, ca, tb, ta)

        def two(head):
            return torch.cat([head(p), head(q)], 1).float()

        joint = (self.delta(p).float() + self.delta(q).float()[:, [0, 2, 1, 3]]) * 0.5
        return two(self.cover), two(self.need), joint


class TrainableEncoder(nn.Module):
    def __init__(self, directory):
        super().__init__()
        self.net, cal = load_encoder(directory, "cpu")
        self.register_buffer("calibration", torch.from_numpy(cal))
        self.pair = Compare()

    def stage(self, ep):
        for k, p in self.named_parameters():
            use = k.startswith(("net.core.heads.", "pair."))
            if ep > 2:
                use = use or k.startswith(
                    (
                        "net.core.context.",
                        "net.core.out.",
                        "net.core.cond.",
                        "net.core.doc.",
                        "net.core.word.",
                        "net.core.tokenctx.",
                        "net.core.edit.",
                        "net.core.extract.",
                        "net.core.bert.params.pooler__",
                        "net.core.bert.params.encoder__layer__8__",
                        "net.core.bert.params.encoder__layer__9__",
                        "net.core.bert.params.encoder__layer__10__",
                        "net.core.bert.params.encoder__layer__11__",
                    )
                )
            p.requires_grad_(use)
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x, aux=False):
        net = self.net
        core = net.core
        mat, words = core.encode(x)
        split = mat.shape[1] - x["svcvalid"].shape[1]
        enc, names = mat[:, :split], mat[:, split:]
        components = ActionView.auxiliary(core, x, enc, words) if aux else ()
        f, _, _ = ActionView.context_view(core, x, enc)
        _, allowed, risk, _, reply, strict = core.heads(f).float().unbind(-1)
        g, z, docs = ActionView.context_view(core, x, enc, True)
        clean = core.heads(g).float()
        parts, ap, rp, _ = net.links(x, z, docs, names)
        directory = x["svcvalid"].any(1)
        heads = torch.stack(
            [
                clean[..., 0],
                torch.where(directory[:, None], ap, allowed),
                torch.where(directory[:, None], rp, risk),
                clean[..., 3],
                reply,
                strict,
            ],
            -1,
        )
        score = net.order(heads.detach().sigmoid(), directory)
        return (score, heads, *components), parts, (g, z, enc, words)


def training_loss(model, x, ix):
    out, parts, context = model(x, True)
    v, _ = structured(out, parts, x, 3, True, True)
    if not len(ix):
        return v
    e, n, g = model.pair(x, *context, ix)
    i, a, b = ix.T
    ys = x["ys"]
    l, r = ys[i, a], ys[i, b]
    y = torch.stack([l, r], 1)

    def avg(loss, mask):
        m = mask.float()

        def acc(z):
            return v.new_zeros(len(v)).index_add(0, i, z.float())

        return acc((loss * m).reshape(len(i), -1).sum(1)) / acc(
            m.reshape(len(i), -1).sum(1)
        ).clamp_min(1)

    proof = y[:, :, 0]
    opposite = proof.flip(1)
    both = (proof >= 0) & (opposite >= 0)
    val = F.binary_cross_entropy_with_logits(e, opposite.clamp_min(0), reduction="none")
    v = v + 0.50 * avg(val, both & (proof == 1))

    # Last remaining support lost when an observed visible subset or edited variant is used.
    mask = (proof == 1) & both
    ta = x["take"][i, a]
    tb = x["take"][i, b]
    overlap = (
        (ta[:, :, None] == tb[:, None, :])
        & x["keep"][i, a, :, None]
        & x["keep"][i, b, None, :]
    ).sum((1, 2))
    count = torch.stack([x["keep"][i, a].sum(1), x["keep"][i, b].sum(1)], 1)
    removed = count - overlap[:, None]
    near = (removed > 0) & (removed.flip(1) <= 1)
    val = F.binary_cross_entropy_with_logits(
        n, 1 - opposite.clamp_min(0), reduction="none"
    )
    v = v + 0.55 * avg(val, mask & near)

    d = y[:, :, 3]
    mask = (d >= 0).all(1)
    yy = d.clamp_min(0)
    ce = F.cross_entropy(g, (yy[:, 0] * 2 + yy[:, 1]).long(), reduction="none")
    p = g.softmax(1)
    marginal = torch.stack([p[:, 2] + p[:, 3], p[:, 1] + p[:, 3]], 1)
    single = torch.stack([out[1][i, a, 3], out[1][i, b, 3]], 1).sigmoid()
    mse = (p[:, 1] - p[:, 2] - yy[:, 1] + yy[:, 0]).square()
    val = ce + 0.7 * mse + 0.35 * (marginal - single).square().mean(1)
    v = v + 0.75 * avg(val, mask)
    return v
