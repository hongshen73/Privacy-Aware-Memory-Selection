"""Fit G components locally. Every run writes a fresh directory."""

from argparse import ArgumentParser
from pathlib import Path
import gzip, json, shutil
import numpy as np

from h4.base import sha, wire, data
from . import trees


def load(directory, head):
    with np.load(directory / (head + ".npz"), allow_pickle=False) as z:
        row = dict(z)
    if row.pop("split").item() != "fit":
        raise ValueError("Training packs must have split='fit'")
    if any(not np.isfinite(v).all() for v in row.values() if v.dtype.kind in "fc"):
        raise ValueError("Non-finite training data")
    return row


def rank_data(folder, head):
    row = load(folder, head)
    x, y, lens = row["x"], row["y"].astype("f"), row["lens"]
    if (
        lens.ndim != 1
        or lens.dtype.kind not in "iu"
        or np.any(lens < 1)
        or sum(lens) != len(x)
        or not len(x)
    ):
        raise ValueError("Expected one positive length per menu")
    if x.shape != (len(x), 698) or y.shape != (len(x), 8 if head == "rank" else 5):
        raise ValueError("Unexpected rank matrix shape")
    x = x.astype("e").astype("f") if head == "rank" else x.astype("f")
    if not np.isfinite(x).all():
        raise ValueError("Invalid feature range")
    return x, y, lens, row.get("group")


def menus(x, y, lens, group=None):
    start = 0
    for n in lens:
        yield x[start : start + n], y[start : start + n]
        start += int(n)


def fit_heads(folder):
    x, y, lens, group = rank_data(folder, "rank")
    if (
        group is None
        or group.shape != lens.shape
        or group.dtype.kind != "U"
        or {int(h[:8], 16) % 3 for h in group} != {0, 1, 2}
    ):
        raise ValueError("Include hashed groups in all three folds")
    src = trees.rank_head(x, y, lens, group)
    corrections = ((k, menus(*rank_data(folder, k))) for k in ("key", "chain"))
    rank = trees.corrected(src, menus(x, y, lens), corrections)
    del x, y
    result = {}
    for head, width, classes in [("unit", 814, 3), ("pieces", 457, 2)]:
        r = load(folder, head)
        x, y, w = r["x"], r["y"], r["w"]
        if (
            x.shape != (len(y), width)
            or y.ndim != 1
            or y.shape != w.shape
            or set(y) != set(range(classes))
            or not (w > 0).all()
        ):
            raise ValueError("Invalid fragment matrix")
        result[head] = trees.fragment_head(head, x, y, w)
        del x, y, w, r
    r = load(folder, "pairs")
    n = len(r["x"])
    if (
        r["x"].shape != (n, 2, 331)
        or r["y"].shape != (n, 2, 9)
        or r["src"].shape != (n,)
        or r["src"].dtype.kind != "U"
    ):
        raise ValueError("Invalid pair matrix")
    for k in ("valid", "distinct", "base"):
        if r[k].shape != (n,) or not np.isin(r[k], [0, 1]).all():
            raise ValueError("Invalid " + k)
    result["merit"] = trees.merit_head(
        [{k: v[i] for k, v in r.items()} for i in range(n)]
    )
    result["rank"], stats = trees.titles(rank)
    return result, stats


def publish(base, dest, heads=None):
    info, manifest = data(base / "model.json"), data(base / "manifest.json")
    for name in ("vocab.json", "terms.json", "tokenizer.json"):
        shutil.copyfile(base / name, dest / name)
    if heads is None:
        shutil.copyfile(base / "trees.gz", dest / "trees.gz")
    else:
        (dest / "trees.gz").write_bytes(
            gzip.compress(wire(heads), compresslevel=6, mtime=0)
        )
        info["files"]["trees.gz"] = sha(dest / "trees.gz")
    if (dest / "u6.safetensors").exists():
        manifest = dict(
            status="local adaptation",
            parameters=manifest["parameters"],
            tokenizer=manifest["tokenizer"],
            source_sha=manifest["sha"],
        )
        manifest["sha"] = info["backbone"] = sha(dest / "u6.safetensors")
    else:
        shutil.copyfile(base / "u6.safetensors", dest / "u6.safetensors")
    (dest / "manifest.json").write_bytes(wire(manifest))
    (dest / "model.json").write_bytes(wire(info))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["titles", "heads", "encoder"])
    parser.add_argument("--base", type=Path, default=Path("models"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=7)
    a = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to keep numerical export checks enabled")
    if a.stage != "titles" and not a.input:
        parser.error("Supply --input")
    if a.output.exists():
        parser.error("Output path must be new")
    from h4 import Selector

    Selector(directory=a.base, cached=True, frozen=False)
    if sha(a.base / "u6.safetensors") != data(a.base / "manifest.json")["sha"]:
        raise ValueError("Unexpected encoder digest")
    a.output.mkdir(parents=True)
    heads = None
    if a.stage == "encoder":
        from .encoder import finetune

        finetune(a.base, a.input, a.output / "u6.safetensors", a.device, a.epochs)
    else:
        if a.stage == "titles":
            heads = data(a.base / "trees.gz")
            heads["rank"], stats = trees.titles(heads["rank"], from_release=True)
        else:
            heads, stats = fit_heads(a.input)
        print("Title head only", json.dumps(stats))
    publish(a.base, a.output, heads)
    Selector(directory=a.output, cached=True, frozen=False)
    print("Saved", a.output)


if __name__ == "__main__":
    main()
