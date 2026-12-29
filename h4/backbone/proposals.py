"""Propose legal subsets and token spans."""

import json, hashlib, re
import torch
from .model import transfer
from .features import pack, combine


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def material(c, ids, spans):
    texts = [
        c.get("sep", " ").join(c["records"][i][l:r] for l, r in ss)
        for i, ss in zip(ids, spans, strict=True)
    ]
    return dict(
        ids=list(ids),
        texts=texts,
        spans=spans,
        changed=sum(c["records"][i] != s for i, s in zip(ids, texts)),
        held=int(not ids),
    )


def permitted(c, a):
    # Literal restrictions only. Semantic authorization and combination risk remain learned.
    ids = a["ids"]
    texts = a["texts"]
    if not len(ids) == len(texts) == len(a["spans"]):
        return False
    if (
        ids != sorted(set(ids))
        or len(ids) > c["limit"]
        or set(ids) & set(c.get("forbidden_ids", []))
    ):
        return False
    for i, s, sp in zip(ids, texts, a["spans"], strict=True):
        if (
            not isinstance(i, int)
            or not 0 <= i < len(c["records"])
            or not s.strip()
            or not sp
            or any(not 0 <= l < r <= len(c["records"][i]) for l, r in sp)
        ):
            return False
        if any(b[0] < a[1] for a, b in zip(sp, sp[1:])):
            return False
        if s != c.get("sep", " ").join(c["records"][i][l:r] for l, r in sp):
            return False
        if any(
            max(l, u) < min(r, v)
            for l, r in sp
            for j, u, v in c.get("forbidden_spans", [])
            if i == j
        ):
            return False
        if sp == [[0, len(c["records"][i])]]:
            continue
        parts = c["parts"][i]
        fixed = c.get("fixed", [[]] * len(c["records"]))[i]
        if c.get("contiguous"):
            if (
                len(sp) != 1
                or sp[0][0] not in [v[0] for v in parts]
                or sp[0][1] not in [v[1] for v in parts]
            ):
                return False
        elif not free_edit(c):
            if any(p not in sp for p in fixed) or any(p not in parts + fixed for p in sp):
                return False
    if c.get("byte_limit") and ids:
        docs = [dict(json.loads(c["headers"][i]), text=s) for i, s in zip(ids, texts, strict=True)]
        if (
            len(
                json.dumps(docs, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
            )
            > c["byte_limit"]
        ):
            return False
    return True


def free_edit(c):
    return c.get("sep") == " […] " and not c.get("contiguous") and not c.get("fixed")


def decode(c, i, tokens, cut):
    text = c["records"][i]
    parts = c["parts"][i]
    whole = [[0, len(text)]]
    if not tokens:
        return whole

    def score(l, r):
        z = [v for u, w, v in tokens if u < r and w > l]
        return sum(z) / len(z) if z else -1000

    if free_edit(c):
        spans = []
        last = False
        for m in re.finditer(r"\w+|[^\w\s]", text):
            l, r = m.span()
            keep = score(l, r) > cut
            if keep:
                if last:
                    spans[-1][1] = r
                else:
                    spans.append([l, r])
            last = keep
        return spans or whole
    if len(parts) < 2:
        return whole
    values = [score(l, r) - cut for l, r in parts]
    if c.get("contiguous"):
        _, l, r = max(
            (sum(values[l:r]), l, r)
            for l in range(len(parts))
            for r in range(l + 1, len(parts) + 1)
        )
        return [[parts[l][0], parts[r - 1][1]]]
    chosen = [p for p, v in zip(parts, values) if v > 0]
    if not chosen or len(chosen) == len(parts):
        return whole
    fixed = c.get("fixed", [[]] * len(c["records"]))[i]
    return sorted(fixed + chosen)


class Proposals:
    @torch.inference_mode()
    def propose(self, c):
        n = len(c["records"])
        if n == 0:
            return [material(c, [], [])], dict(
                original_space=1, proposed_sets=1, truncated_sets=0, rejected=0, legal=1
            )
        if not 1 <= n <= 13:
            raise ValueError("Expected 1 to 13 candidate records")
        bank = [m for m in range(1 << n) if m.bit_count() <= c["limit"]]
        ids = [[j for j in range(n) if m >> j & 1] for m in bank]
        full = [[[0, len(s)]] for s in c["records"]]
        row = pack(c, [], self.tok, {i: s for i, s in enumerate(full)})
        row.update(visible=ids, orig=ids, meta=[[len(ix) / 10, 0, 0] for ix in ids])
        x = transfer(combine([row]), self.dev)
        mat, words = self.network.core.encode(x)
        route, z = self.network.core.propose(x, mat)
        if not torch.isfinite(route).all():
            raise ValueError("Nonfinite proposal")
        routes = route[0].tolist()
        order = sorted(range(len(ids)), key=lambda j: (-routes[j], bank[j]))
        if len(order) > 256:
            order = list(
                dict.fromkeys(order[:64] + [i for i, m in enumerate(bank) if m.bit_count() <= 1])
            )
        ctx = self.network.core.tokenctx(
            torch.cat([mat[:, 1].mean(1)[:, None].expand(-1, n, -1), z], -1)
        )
        edit = self.network.core.edit(ctx)[0, :, 0].tolist()
        i, j, p, _, _ = x["tokens"].T
        w = (
            self.network.core.extract(
                torch.nn.functional.gelu(self.network.core.word(words[p]) + ctx[i, j])
            )
            .flatten()
            .tolist()
        )
        toks = [[] for _ in range(n)]
        for h, s in enumerate(row["seq"][3:]):
            head = c["headers"][h]
            pre = (head + " " if head.startswith("{") else head + ": ") if head else ""
            enc = self.tok.encode(pre + c["records"][h], add_special_tokens=False)
            assert tuple(enc.ids) == s
            toks[h] = [(u - len(pre), v - len(pre)) for u, v in enc.offsets if v > u >= len(pre)]
        start = 0
        for h in range(n):
            end = start + len(toks[h])
            toks[h] = [(u, v, a) for (u, v), a in zip(toks[h], w[start:end], strict=True)]
            start = end
        assert start == len(w)
        edits = [
            [decode(c, h, toks[h], cut) if edit[h] > threshold else full[h] for h in range(n)]
            for threshold, cut in [(0, 0), (-2, 0.65)]
        ]
        pool = []
        seen = set()
        denied = 0
        for j in order:
            ix = ids[j]
            for sp in [full] + edits:
                a = material(c, ix, [sp[h] for h in ix])
                key = (tuple(ix), tuple(a["texts"]))
                if key in seen:
                    continue
                seen.add(key)
                if not permitted(c, a):
                    denied += 1
                    continue
                pool.append(a)
        return pool, dict(
            original_space=len(bank),
            proposed_sets=len(order),
            truncated_sets=len(bank) - len(order),
            rejected=denied,
            legal=len(pool),
        )
