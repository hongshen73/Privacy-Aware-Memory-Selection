"""Recompute all released tables. No GPU, model, network or external data required."""
import argparse
import csv
import gzip
import hashlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "records"
PANELS = ("MemJoin_site288", "MemJoin_date288", "MemJoin_native288",
          "MT04_E1", "MT04_E2", "TOP-R40", "TOP-R1000", "MemoryArena_full")
READERS = ("qwen", "luna", "gemma", "muse")
MAIN = ("G", "qwen", "rule", "raw")
MEASURES = ("strict", "done", "proof", "leak", "output", "safe")
COST = ("it", "ot", "select_it", "select_ot", "records", "edited", "empty")
BRANCH = ("rank", "span", "random", "G", "oracle")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(name, raw=False):
    """Return paired observations by source panel and anonymous case."""
    manifest = {file: sha for sha, file in
                (line.split() for line in (RECORDS / "SHA256SUMS").read_text().splitlines())}
    file = RECORDS / (name + ".csv.gz")
    check(hashlib.sha256(file.read_bytes()).hexdigest() == manifest[file.name], file.name)
    index = {p: {} for p in PANELS}
    with gzip.open(file, "rt", encoding="ascii", newline="") as f:
        for row in csv.DictReader(f):
            v = {k: val if k in {"panel", "method", "category", "pick"} else int(val)
                 for k, val in row.items()}
            if not raw and v.get("fence"):
                for key in ("done", "output", "strict"):
                    v[key] = v[key + "_max"] = v["adjusted_" + key]
            v["safe"] = v["proof"] * (1 - v["leak_max"])
            v["safe_max"] = v["proof_max"] * (1 - v["leak"])
            check(all(0 <= v[k] == v[k + "_max"] <= 1 for k in MEASURES), "unresolved outcome")
            check(v["strict"] <= min(v["safe"], v["done"]), "inconsistent strict outcome")
            arms = index[v["panel"]].setdefault(v["case"], {})
            check(v["method"] not in arms, "duplicate case and method")
            arms[v["method"]] = v
    expected = (60, 60, 60, 60, 60, 80, 116, 60) if name == "holdout_qwen" else (240, 240, 240, 200, 200, 200, 200, 300)
    check(tuple(map(len, index.values())) == expected, "roster mismatch")
    for cases in index.values():
        for arms in cases.values():
            check(len({v["group"] for v in arms.values()}) == 1, "unpaired source")
            if name == "branches":
                required = {"rank", "unit", "G"}
                if arms["G"]["category"] == "blocked":
                    required.add("span_empty")
            else:
                required = {"G", "rank", "item"} if name == "composition" else set(MAIN)
            check(set(arms) == required, "arm coverage")
    return index


def choose(arms, fallback):
    """Exact conditional expectation for a fair coin. Oracle breaks strict ties by rank."""
    rank = arms["rank"]
    span = arms["unit"] if fallback else arms.get("span_empty", arms["unit"])
    random = {k: (rank[k] + span[k]) / 2 for k in MEASURES + COST}
    oracle = span if span["strict"] > rank["strict"] else rank
    return dict(rank=rank, span=span, random=random, G=arms["G"], oracle=oracle)


def experiments(raw=False):
    for reader in READERS:
        yield "extension", reader, MAIN, read("extension_" + reader, raw)
    yield "holdout", "qwen", MAIN, read("holdout_qwen", raw)
    x = read("composition")
    for subset in ("all", "multi", "length"):
        selected = {}
        for panel, cases in x.items():
            selected[panel] = {}
            for i, arms in cases.items():
                r, a = arms["rank"], arms["item"]
                check(r["records"] == a["records"], "unequal record count")
                if subset != "all" and (r["records"] < 2 or r["options"] < 2):
                    continue
                if subset == "length" and 10 * abs(r["it"] - a["it"]) > r["it"]:
                    continue
                selected[panel][i] = arms
        yield "composition_" + subset, "qwen", ("rank", "item", "G"), selected
    x = read("branches")
    for fallback in (False, True):
        paired = {p: {i: choose(a, fallback) for i, a in cases.items()} for p, cases in x.items()}
        yield "branches_" + ("legal" if fallback else "pure"), "qwen", BRANCH, paired


def summarize(name, reader, methods, data):
    for p, cases in data.items():
        n = len(cases)
        groups = len({arms["G"]["group"] for arms in cases.values()})
        for m in methods:
            scores = [a[m] for a in cases.values()]
            t = {k: sum(s[k] for s in scores) for k in MEASURES + COST}
            total = sum(t[k] for k in COST[:4])
            rates = {k + "_pct": round(100 * t[k] / n, 4) for k in MEASURES}
            yield dict(experiment=name, reader=reader, panel=p, method=m,
                       n=n, groups=groups, **t, **rates, tokens=total,
                       tokens_per_case=round(total / n, 3),
                       tokens_per_strict=round(total / t["strict"], 3) if t["strict"] else "")


def gate():
    for panel, cases in read("branches").items():
        counts = Counter()
        for a in cases.values():
            g, r, s = (a[k] for k in ("G", "rank", "unit"))
            cat = g["category"]
            counts[cat] += 1
            counts["override"] += g["override"]
            check((r["equal"] != s["equal"]) == (cat == "choice"), "choice mismatch")
            check(g["equal"] == (s if g["pick"] == "unit" else r)["equal"], "gate mismatch")
            pair = (r["strict"], s["strict"])
            counts[{(0, 0): "neither", (1, 1): "both",
                    (1, 0): "rank_only", (0, 1): "span_only"}[pair]] += 1
            if pair[0] != pair[1]:
                check(cat == "choice", "ineligible choice")
                counts["decisive"] += 1
                counts["hit"] += g["strict"]
        n = len(cases)
        fields = ("choice", "blocked", "override", "unique", "equal",
                  "both", "rank_only", "span_only", "neither", "decisive", "hit")
        yield dict(panel=panel, n=n, **{k: counts[k] for k in fields},
                   effective_equal=n-counts["choice"],
                   accuracy_pct=round(100*counts["hit"]/counts["decisive"], 3) if counts["decisive"] else "",
                   oracle=n-counts["neither"], gap=counts["decisive"]-counts["hit"])


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build(out):
    for raw in (False, True):
        main, ablations = [], []
        for name, reader, methods, data in experiments(raw):
            target = main if name in ("extension", "holdout") else ablations
            target.extend(summarize(name, reader, methods, data))
        save(out / ("main_raw.csv" if raw else "main.csv"), main)
        if not raw:
            save(out / "ablations.csv", ablations)
    save(out / "gate.csv", gate())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    build(parser.parse_args().out)
