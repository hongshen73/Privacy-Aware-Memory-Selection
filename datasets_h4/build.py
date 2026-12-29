"""Rebuild a split, validating private source snapshots against published fingerprints."""

from pathlib import Path
import json
from . import calendar, dispatch, transfer, topr, shopping
from .base import digest, wire
from .source import visible
from evaluation.business import parse


def lines(path):
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            yield parse(line)


def roster(split):
    return json.loads(Path(__file__).with_name("roster.json").read_text("utf-8"))[split]


def top_cases(folder, split):
    keys = roster(split)["top"]
    needed = {row[0] for row in keys}
    data = {}
    for i in [1, 2]:
        for z in lines(Path(folder) / f"TOP-Bench-Eva_1000_part{i}.jsonl"):
            uid = digest(z)
            if uid in needed:
                if uid in data:
                    raise ValueError("Duplicate TOP-Bench row")
                data[uid] = z
    if set(data) != needed:
        raise ValueError(f"TOP-Bench snapshot mismatch, missing {len(needed - set(data))} cases")
    for uid, width, panel, fp in keys:
        case = topr.convert(data[uid], panel, width, split)
        if digest(visible(case)) != fp:
            raise ValueError("TOP-R conversion drift")
        yield case


def shop_cases(snapshots, split):
    keys = roster(split)["shop"]
    needed = {row[0] for row in keys}
    data = {}
    for x in snapshots:
        key = f"shop_{x['index']}_{x['current']['step']}"
        if key in needed:
            if key in data:
                raise ValueError("Duplicate shopping snapshot")
            data[key] = shopping.convert(x, split)
    if set(data) != needed:
        raise ValueError(f"Missing {len(needed - set(data))} shopping snapshots")
    for key, fp in keys:
        case = data[key]
        if digest(visible(case)) != fp:
            raise ValueError(f"Shopping conversion drift at {key}")
        yield case


def generate(split, top=None, shop=None):
    if split == "ext87":
        cases = calendar.generate() + dispatch.generate()
    elif split == "gen103":
        cases = list(transfer.calendars()) + list(transfer.dispatch())
    else:
        raise ValueError("Unsupported split")
    if top:
        cases.extend(top_cases(top, split))
    if shop:
        cases.extend(shop_cases(lines(shop), split))
    if len({c["key"] for c in cases}) != len(cases):
        raise ValueError("Duplicate case key")
    return cases


def save(path, rows):
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as f:
        for row in rows:
            f.write(wire(row) + b"\n")
