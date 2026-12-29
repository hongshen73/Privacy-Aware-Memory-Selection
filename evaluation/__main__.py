"""Offline prompt rendering and receipt grading. No API client or network access."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from datasets_h4.build import lines, save
from datasets_h4.source import whole
from .score import checked, grade, prompt, trace
from .topr_acceptance import audit


def render(cases, args):
    actions = lines(args.actions) if args.actions else (None for _ in cases)
    for c, item in zip(cases, actions, strict=True):
        if item is None:
            a, selection = whole(c), "all records"
        else:
            if item["key"] != c["key"]:
                raise ValueError("Actions must be in case order")
            a, selection = checked(c, item["action"]), item.get("route", item.get("selection"))
        yield dict(key=c["key"], action=a, selection=selection, **prompt(c, a))


def score(cases, args):
    by_key = {c["key"]: c for c in cases}
    rows, seen, arms = [], set(), set()
    traces = defaultdict(list)
    for r in lines(args.receipts):
        key = r["key"]
        arm = r["model"], r["method"]
        if (
            key not in by_key
            or (key, arm) in seen
            or not all(isinstance(a, str) and a for a in arm)
        ):
            raise ValueError("Unexpected, duplicate or invalid receipt")
        seen.add((key, arm))
        arms.add(arm)
        c = by_key[key]
        g = grade(c, r)
        rows.append(g)
        if c["panel"].startswith("TOP-R"):
            traces[c["panel"]].append(trace(c, r, g))
    if not arms:
        raise ValueError("Empty receipt set")
    if args.methods and set(args.methods) != {method for _, method in arms}:
        raise ValueError("Method roster mismatch")
    if len({model for model, _ in arms}) != 1:
        raise ValueError("Evaluate each executor separately")
    missing = len(cases) * len(arms) - len(rows)
    for panel in {c["panel"] for c in cases if c["panel"].startswith("TOP-R")}:
        expected = [
            (m, a, c["key"], "single_empty_history")
            for m, a in sorted(arms)
            for c in cases
            if c["panel"] == panel
        ]
        result = audit(traces[panel], expected, Path(str(args.out) + ".audit") / panel)
        print(panel, result["status"], result["report"])
        if result["status"] != "complete":
            raise ValueError(f'Incomplete TOP-R audit {result["issues"]}')
    if missing:
        raise ValueError(f"Incomplete roster, {missing} missing receipts")
    save(args.out, rows)
    print(len(rows), dict(Counter((r["panel"], r["method"]) for r in rows)))


def main():
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable protocol checks")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("render")
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--raw", action="store_true")
    choice.add_argument("--actions")
    q = sub.add_parser("score")
    q.add_argument("--receipts", required=True)
    q.add_argument("--methods", nargs="+", help="Expected method names for this executor")
    for command in [p, q]:
        command.add_argument("--cases", required=True)
        command.add_argument("--out", required=True)
    args = parser.parse_args()
    cases = list(lines(args.cases))
    if not cases or len({c["key"] for c in cases}) != len(cases):
        raise ValueError("Expected nonempty cases with unique keys")
    if args.command == "render":
        save(args.out, list(render(cases, args)))
    else:
        score(cases, args)


if __name__ == "__main__":
    main()
