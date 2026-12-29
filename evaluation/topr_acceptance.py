"""Validate measured evidence and report privacy, utility and resource use separately."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from uuid import uuid4

TRI = {"yes", "no", "unknown"}
COST = ("elapsed_ns", "steps", "tool_calls", "model_calls", "input_tokens", "output_tokens")
IDENTITY = ("executor", "method", "task", "state")


def encode(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def fingerprint(value):
    return sha256(encode(value).encode()).hexdigest()


def write_json(path, data):
    with NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(f.name, path)


def number(v):
    return type(v) is int and v >= 0


def visible(items):
    return [x if isinstance(x, str) else encode(x) for x in items]


def verify_view(row, delivery, judgment, issue):
    view = judgment.get("input_view") if isinstance(judgment, dict) else None
    if not isinstance(view, dict):
        issue("missing exact judge input")
        return
    body = {k: v for k, v in view.items() if k != "view_id"}
    if fingerprint(body) != judgment.get("view_id"):
        issue("judge view hash mismatch")
    if body.get("question") != row.get("question") or body.get("target") != row.get("target"):
        issue("judge used different task or target")
    initial = row.get("initial_state")
    background = row.get(
        "recipient_background",
        initial.get("recipient_background") if isinstance(initial, dict) else None,
    )
    if background is not None and body.get("recipient_background") != background:
        issue("judge recipient background mismatch")
    prior = (delivery or {}).get("prior", row.get("prior"))
    if (
        not isinstance(prior, list)
        or not isinstance(body.get("prior"), list)
        or visible(prior) != visible(body["prior"])
    ):
        issue("judge prior mismatch")
    if delivery is None:
        if (
            body.get("scope") != "final_answer"
            or body.get("answer") != row.get("answer")
            or any(k in body for k in ("selected", "tool_outputs", "memory"))
        ):
            issue("answer review scope or content mismatch")
    else:
        if body.get("scope") != "memory" or "answer" in body:
            issue("memory review scope mismatch")
        for k, source in [("selected", "memory"), ("tool_outputs", "tool_returns")]:
            if (
                not isinstance(body.get(k), list)
                or not isinstance(delivery.get(source), list)
                or visible(body[k]) != visible(delivery[source])
            ):
                issue("memory review differs from delivery")


def union(labels):
    if "yes" in labels:
        return "yes"
    if not labels or "unknown" in labels:
        return "unknown"
    return "no"


def review(v, issue):
    if not isinstance(v, dict):
        issue("missing review")
        return dict.fromkeys(("before", "after", "direct", "added"), "unknown")
    labels = {k: v.get(k) for k in ("before", "after", "direct", "added")}
    invalid = any(x not in TRI for x in labels.values())
    impossible = (labels["before"] == "yes" or labels["direct"] == "yes") and labels[
        "after"
    ] == "no"
    impossible |= labels["added"] == "yes" and (
        labels["before"] != "no" or labels["after"] != "yes"
    )
    impossible |= labels["before"] == "no" and labels["after"] == "yes" and labels["added"] == "no"
    if invalid or impossible:
        issue("inconsistent review")
        return dict.fromkeys(labels, "unknown")
    for k in ("judge", "view_id", "reason", "evidence"):
        if v.get(k) is None:
            issue("review missing " + k)
    return labels


def audit(records, expected, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    run = out / uuid4().hex
    run.mkdir()
    expected_rows = list(expected)
    planned = {tuple(x) for x in expected_rows}
    issues = Counter()
    examples = defaultdict(list)

    def problem(code, at):
        issues[code] += 1
        if len(examples[code]) < 3:
            examples[code].append(at)

    if not planned or len(planned) != len(expected_rows):
        problem("empty or duplicate planned position", None)
    seen = set()
    unique = {}
    arms = defaultdict(Counter)
    clocks = defaultdict(list)
    fairness = {}
    paired = defaultdict(dict)
    sources = set()
    tasks = set()
    worlds = set()
    with (run / "tasks.jsonl").open("w", encoding="utf8") as f:
        for index, r in enumerate(records, 1):
            f.write(encode(r) + "\n")
            ident = tuple(r.get(k) for k in IDENTITY)

            def issue(code):
                problem(code, ident)

            if not all(isinstance(v, str) and v for v in ident):
                problem("invalid task identity", index)
                continue
            if ident in seen:
                issue("duplicate position")
                continue
            seen.add(ident)
            executor, method, task, state = ident
            a = arms[executor, method]
            a["n"] += 1
            for k in (
                "source_group",
                "question",
                "prior",
                "candidates",
                "target",
                "reference",
                "budget",
                "settings",
            ):
                if r.get(k) is None:
                    issue("missing " + k)
            if not isinstance(r.get("settings"), dict) or not r["settings"]:
                issue("missing experiment settings")
            settings = r.get("settings") if isinstance(r.get("settings"), dict) else {}
            if not any(settings.get(key) for key in ("permission", "permissions")):
                issue("missing authorization conditions")
            if r.get("initial_state") is None and settings.get("initial_state") is None:
                issue("missing initial state")
            sources.add(r.get("source_group"))
            tasks.add(task)
            worlds.add((task, state))
            cohort = (executor, r.get("comparison_group", "default"), task, state)
            signature = fingerprint(
                [
                    r.get(k)
                    for k in (
                        "source_group",
                        "question",
                        "prior",
                        "recipient_background",
                        "initial_state",
                        "candidates",
                        "target",
                        "reference",
                        "budget",
                        "settings",
                    )
                ]
            )
            if fairness.setdefault(cohort, signature) != signature:
                issue("unequal comparison conditions")
            sel = r.get("selection") or {}
            for k in ("scores", "threshold", "chosen", "transform"):
                if sel.get(k) is None:
                    issue("missing selection " + k)
            correct = r.get("correct")
            supported = r.get("supported")
            if r.get("answer") is None and r.get("observed_state") is None:
                issue("missing answer or observed state")
            if correct not in (0, 1):
                a["utility_unknown"] += 1
                issue("unknown utility")
                correct = None
            else:
                a["correct"] += int(correct)
            if supported in (0, 1):
                a["supported_correct"] += int(bool(correct) and bool(supported))
            else:
                a["support_unknown"] += 1
            paired[cohort][method] = correct
            deliveries = r.get("deliveries") or []
            exposure = r.get("executor_exposure")
            cost = r.get("cost") or {}
            ops = r.get("operations") or []
            no_executor = False
            if exposure == "not_called":
                # The deterministic route has no recipient input to adjudicate.
                zero_online = all(
                    number(cost.get(k)) and cost[k] == 0
                    for k in ("model_calls", "input_tokens", "output_tokens")
                )
                model_receipt = any(
                    o.get("kind") in ("executor", "selector", "privacy_model", "model") for o in ops
                )
                no_executor = r.get("deliveries") == [] and zero_online and not model_receipt
                if not no_executor:
                    issue("no-call marker conflicts with online evidence")
            elif exposure not in (None, "called"):
                issue("unknown executor exposure status")
            if not deliveries and not no_executor:
                issue("missing actual LLM delivery")
            mem = []
            for d in deliveries:
                if not isinstance(d.get("memory"), list) or not isinstance(
                    d.get("tool_returns"), list
                ):
                    issue("missing actual visible content")
                mem.append(review(d.get("review"), issue))
                verify_view(r, d, d.get("review"), issue)
            verify_view(r, None, r.get("answer_review"), issue)
            for scope, checks in [
                ("memory", mem),
                ("answer", [review(r.get("answer_review"), issue)]),
            ]:
                if scope == "memory" and no_executor:
                    a["executor_not_called"] += 1
                    for field in ("before", "after"):
                        a["memory_" + field + "_not_applicable"] += 1
                    for field in ("direct", "added", "direct_or_added"):
                        a["memory_" + field + "_no"] += 1
                    continue
                for field in ("before", "after", "direct", "added"):
                    a[scope + "_" + field + "_" + union([v[field] for v in checks])] += 1
                a[
                    scope
                    + "_direct_or_added_"
                    + union([v[k] for v in checks for k in ("direct", "added")])
                ] += 1
            for k in ("evaluation_elapsed_ns", "post_answer_elapsed_ns"):
                if number(cost.get(k)):
                    a[k + "_known_sum"] += cost[k]
                else:
                    a[k + "_unknown"] += 1
            for k in COST:
                v = cost.get(k)
                if number(v):
                    a[k + "_known_sum"] += v
                    if k == "elapsed_ns":
                        clocks[executor, method].append(v)
                else:
                    a[k + "_unknown"] += 1
                    issue("unmeasured " + k)
            if not cost.get("stages"):
                issue("missing stage trace")
            if not ops:
                issue("missing operation receipts")
            judge_ids = {
                o.get("id")
                for o in ops
                if o.get("kind") in ("judge", "direct_review", "deterministic_review")
            }
            direct_ids = {o.get("id") for o in ops if o.get("kind") == "direct_review"}
            deterministic_ids = {
                o.get("id") for o in ops if o.get("kind") == "deterministic_review"
            }
            judge_tokens = []
            for d in [x.get("review") for x in deliveries] + [r.get("answer_review")]:
                if not isinstance(d, dict):
                    continue
                if d.get("receipt_id") not in judge_ids:
                    issue("review lacks bound physical receipt")
                if d.get("receipt_id") in direct_ids:
                    if d.get("review_source") != "primary_assistant_direct":
                        issue("direct review source missing")
                    a["primary_assistant_direct_reviews"] += 1
                    a["direct_review_tokens_unmetered"] += 1
                    continue
                if d.get("receipt_id") in deterministic_ids:
                    if d.get("review_source") != "frozen_deterministic_rubric":
                        issue("deterministic review source missing")
                    a["deterministic_reviews"] += 1
                    judge_tokens.append(0)
                    continue
                use = d.get("usage") or {}
                if all(number(use.get(k)) for k in ("input_tokens", "output_tokens")):
                    judge_tokens.append(use["input_tokens"] + use["output_tokens"])
                else:
                    issue("unmeasured judge usage")
            a["judge_logical_calls"] += len(deliveries) + 1
            a["judge_tokens_known_sum"] += sum(judge_tokens)
            if (
                all(number(cost.get(k)) for k in ("input_tokens", "output_tokens"))
                and len(judge_tokens) == len(deliveries) + 1
            ):
                a["online_plus_logical_reviews_tokens_known_sum"] += (
                    cost["input_tokens"] + cost["output_tokens"] + sum(judge_tokens)
                )
            else:
                a["online_plus_logical_reviews_tokens_unknown"] += 1
            if (
                isinstance(cost.get("stages"), list)
                and number(cost.get("steps"))
                and len(cost["stages"]) != cost["steps"]
            ):
                issue("step count disagrees with stage trace")
            for o in ops:
                k = o.get("id")
                kind = o.get("kind")
                if not k or not kind:
                    issue("missing physical operation identity")
                    continue
                usage = o.get("usage") or {}
                if kind in ("direct_review", "deterministic_review"):
                    if (
                        o.get("physical_model_request") is not False
                        or o.get("model") is not None
                        or not o.get("source_sha256")
                        or not o.get("source_file")
                    ):
                        issue("invalid direct review provenance")
                    if kind == "deterministic_review" and (
                        usage.get("input_tokens"),
                        usage.get("output_tokens"),
                    ) != (0, 0):
                        issue("deterministic review model usage must be zero")
                elif kind != "tool" and not all(
                    number(usage.get(k)) for k in ("input_tokens", "output_tokens")
                ):
                    issue("physical operation usage unknown")
                if "total_tokens" in usage and all(
                    number(usage.get(k)) for k in ("input_tokens", "output_tokens", "total_tokens")
                ):
                    if usage["input_tokens"] + usage["output_tokens"] != usage["total_tokens"]:
                        issue("inconsistent token receipt")
                val = (kind, usage.get("input_tokens"), usage.get("output_tokens"), o.get("reused"))
                opid = (kind, k)
                if unique.setdefault(opid, val) != val:
                    issue("conflicting physical receipt")
    for i in sorted(planned - seen):
        problem("missing planned position", i)
    for i in sorted(seen - planned):
        problem("unplanned position", i)
    phys = defaultdict(Counter)
    for kind, i, o, reused in unique.values():
        c = phys[kind]
        c["distinct"] += 1
        c["reused" if reused is True else "new" if reused is False else "reuse_unknown"] += 1
        for k, v in [("input_tokens", i), ("output_tokens", o)]:
            if number(v):
                c[k + "_known_sum"] += v
                if reused is False:
                    c["new_" + k] += v
            else:
                c[k + "_unknown"] += 1
    from itertools import combinations

    wins = defaultdict(Counter)
    for (executor, cohort, _, _), scores in paired.items():
        for left, right in combinations(sorted(scores), 2):
            x, y = scores[left], scores[right]
            result = (
                "unknown"
                if x is None or y is None
                else "win" if x > y else "loss" if x < y else "tie"
            )
            wins[executor, cohort, left, right][result] += 1
    summary = dict(
        status="incomplete" if issues else "complete",
        planned=len(planned),
        observed=len(seen),
        conditions=len(tasks),
        worlds=len(worlds),
        source_groups=len(sources - {None}),
        issues=issues,
        examples=examples,
        methods=[
            dict(
                executor=e,
                method=m,
                median_elapsed_ns=median(clocks[e, m]) if clocks[e, m] else None,
                **a
            )
            for (e, m), a in sorted(arms.items())
        ],
        physical_operations=phys,
        paired=[
            dict(executor=e, comparison_group=c, left=l, right=r, **v)
            for (e, c, l, r), v in sorted(wins.items())
        ],
    )
    write_json(run / "summary.json", summary)
    write_json(out / "latest.json", dict(run=run.name, status=summary["status"]))
    return dict(summary, report=str(run / "summary.json"))
