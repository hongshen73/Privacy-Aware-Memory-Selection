"""Fine-tune the G encoder on local annotated menus and export its inference state."""

from collections import Counter, defaultdict
from pathlib import Path
import itertools, random, math, json
import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from h4.encoder import pack_public
from h4.backbone.batch import combine
from h4.backbone.model import transfer
from .loss import TrainableEncoder, training_loss

SEED = 6701
LR = {"new": 0.00035, "bert": 0.000002, "readout": 0.000025}


def prepare(items, tok):
    rows = []
    for item in items:
        if item["split"] != "fit":
            raise ValueError("Training rows must have split=fit")
        actions = item["actions"]
        row = pack_public(item["public_input"], actions, tok)
        n = len(actions)
        labels = np.asarray(item["labels"], dtype=np.float32)
        if (
            not row["n"]
            or not n
            or labels.shape != (n, 7)
            or not np.isin(labels, [-1, 0, 1]).all()
        ):
            raise ValueError("Expected non-empty menus of seven masked binary labels")
        real = item.get("real", n)
        if not 0 <= real <= n or (labels[real:, 3:6] != -1).any():
            raise ValueError("Mask execution labels on unobserved contrasts")
        row.update(
            group=item["group"],
            cf=item.get("cf", ""),
            real=real,
            y=labels,
            words=item.get("words", []),
            bindings=item.get("bindings", []),
        )
        rows.append(row)
    by = Counter(r["group"] for r in rows if not r["cf"])
    if not by or set(r["group"] for r in rows) != set(by):
        raise ValueError("Supply at least one observed example per group")
    for r in rows:
        r["weight"] = (
            (len(rows) / len(by)) / by[r["group"]] * (0.35 if r["cf"] else 1.0)
        )
    return rows


def plan(rows):
    bins = defaultdict(list)
    for r in rows:
        if r["n"]:
            bins[r.get("cf", "") == "span", r["n"], (len(r["orig"]) - 1) // 16].append(
                r
            )
    for key, items in sorted(bins.items()):
        batch = []
        tokens = 0
        actions = 0
        budget = 0
        for r in sorted(items, key=lambda r: sum(len(t) for t in r["seq"])):
            n = sum(len(t) + 2 for t in r["seq"])
            a = len(r["orig"])
            if batch and (
                len(batch) >= 68
                or tokens + n > 44200
                or actions + a > 1200
                or budget + a**2 > 45000
            ):
                yield batch
                batch = []
                tokens = 0
                actions = 0
                budget = 0
            tokens += n
            actions += a
            budget += a**2
            batch.append(r)
        if batch:
            yield batch


def encode(rows, device):
    x = combine(rows, True)
    # Map distinct BERT token positions back to the recipient-visible substrings.
    first = {}
    off = 0
    for tok, idx, wt in x["chunks"]:
        for j, r in enumerate(idx):
            first.setdefault(int(r), []).append(off + tok.shape[1] * j + 1)
        off += tok.size
    index = []
    changed = []
    for i, r in enumerate(rows):
        vis = r["visible"]
        m = len(vis)
        bank = {}
        for v in set(j for ids in vis for j in ids):
            seq = r["seq"][3 + v]
            p = first[x["lookup"][i, 3 + v]]
            bank[v] = [
                (int(n), p[h // 510] + h % 510)
                for h, n in enumerate(seq[:510])
                if n > 1035
            ]
        vsets = [set(s) for s in vis]

        def offsets(a, b):
            seen = {n for v in vsets[b] - vsets[a] for n, h in bank[v]}
            tok = [
                h
                for v in vis[a]
                if v not in vsets[b]
                for n, h in bank[v]
                if n not in seen
            ]
            if len(tok) > 8:
                tok = tok[:4] + tok[-4:]
            return tok + [-1] * (8 - len(tok))

        orig = [j for j in range(m) if vis[j]]
        k = r["real"]
        pairs = list(itertools.combinations([j for j in orig if j < k], 2))
        # Sparse structural edges. Every paired endpoint has an actual teacher label or an explicit mask.
        more = [j for j in orig if j >= k]
        for j in more:
            near = [
                h
                for h in orig
                if h != j
                and (h < j or h < k)
                and (r["orig"][h] == r["orig"][j] or len(vsets[h] ^ vsets[j]) <= 1)
            ]
            pairs.extend((h, j) for h in near[:3])
        if r.get("cf") == "span":
            pairs = [
                (h, j)
                for h, j in itertools.combinations(orig, 2)
                if r["orig"][h] == r["orig"][j]
            ]
        for a, b in pairs:
            index.append((i, a, b))
            changed.append([offsets(a, b), offsets(b, a)])
    x["delta"] = np.asarray(changed, dtype=np.int64).reshape(-1, 2, 8)
    return transfer(x, device), torch.tensor(
        index, dtype=torch.long, device=device
    ).reshape(-1, 3)


def finetune(directory: Path, inputs: Path, output: Path, device="cpu", epochs=7):
    if not 1 <= epochs <= 8:
        raise ValueError("Use 1 to 8 epochs")
    torch.manual_seed(SEED)
    device = torch.device(device)
    tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
    with inputs.open(encoding="utf8") as stream:
        rows = prepare((json.loads(line) for line in stream if line.strip()), tok)
    net = TrainableEncoder(directory).to(device)
    net.stage(3)
    param = defaultdict(list)
    for name, p in net.named_parameters():
        if p.requires_grad:
            param[
                (
                    "new"
                    if name.startswith("pair.")
                    else "bert" if name.startswith("net.core.bert.") else "readout"
                )
            ].append(p)
    opt = torch.optim.AdamW(
        [dict(params=v, lr=LR[k], tag=k) for k, v in param.items()],
        weight_decay=0.01,
        fused=device.type == "cuda",
    )
    groups = list(plan(rows))
    for ep in range(1, epochs + 1):
        net.train()
        net.stage(ep)
        order = list(range(len(groups)))
        random.Random(SEED + ep).shuffle(order)
        cost = 0
        seen = 0
        for j, k in enumerate(order):
            x, ix = encode(groups[k], device)
            opt.zero_grad(set_to_none=True)
            for group in opt.param_groups:
                group["lr"] = (
                    LR[group["tag"]]
                    * (0.4 + 0.6 * math.cos(math.pi * (ep - 1 + j / len(order)) / 16))
                    * (min(1.0, (j + 1) / 25) if ep in (1, 3) else 1)
                )
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                v = training_loss(net, x, ix)
                loss = (v * x["weights"]).mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            cost += float(loss.detach()) * len(v)
            seen += len(v)
        print("epoch", ep, "loss", cost / seen, flush=True)
    save_file(
        {
            k: v.detach().cpu().contiguous()
            for k, v in net.state_dict().items()
            if k.startswith("net.") or k == "calibration"
        },
        str(output),
    )
