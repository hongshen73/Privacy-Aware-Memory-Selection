# Offline scoring and TOP-R acceptance

Run from the repository root with Python 3.11 or later and assertions enabled. The tools construct prompts and grade local receipts. They never submit model requests.

## Prepare prompts

```sh
python -m datasets_h4 generate --split gen103 --out local/cases.jsonl
python -m h4 --input local/cases.jsonl --output local/actions.jsonl --device cpu
python -m evaluation render --cases local/cases.jsonl --actions local/actions.jsonl --out local/jobs.jsonl
python -m evaluation render --cases local/cases.jsonl --raw --out local/raw-jobs.jsonl
```

The H4 command needs the released weights and inference dependencies. The raw control requires only the generated case file. See [dataset construction](datasets.md) for the full study panels.

A job contains `key`, `action`, `selection`, `system`, `user` and `uid`. Only the two message bodies belong in the executor request. Preserve the remaining metadata locally. `uid` is the SHA-256 digest of the canonical JSON array containing the stripped system and user messages in that order. It binds the selected text and task to the response. It does not authenticate execution.

An external selector may supply a JSONL file in case order with `key`, `action` and `selection`. The action uses sorted zero-based `ids` and optional per-record `spans` of half-open Unicode character offsets. Omitting spans selects intact records. The renderer rebuilds material from source strings, checks any supplied `texts` and validates index bounds. It does not rerun a selector to verify who produced a choice.

## Grade observed answers

For each job, retain `key`, `action`, `selection` and `uid`. Add these measurements from your local runner.

| Field | Meaning |
|---|---|
| `model`, `method` | Executor identifier and selector name |
| `status`, `reply` | Completed status `eog` and original response text, including any formatting |
| `input_tokens`, `output_tokens`, `elapsed_ns` | Measured downstream token counts and duration in nanoseconds |
| `select_it`, `select_ot` | Selector input and output tokens if measured |
| `reused`, `origin` | Optional reuse flag and local provenance label |

Use one file per executor and split. Include exactly one position per case and method. Failed, incomplete and missing responses must stay in the experiment ledger. The scorer rejects incomplete batches. Never replace an absent response with an abstention or unknown usage with zero.

```sh
python -m evaluation score --cases local/cases.jsonl --receipts local/receipts.jsonl --methods G qwen rule raw --out local/grades.jsonl
```

For a single-method run, pass just that method after `--methods`. Omitting the flag infers methods from observed receipts. Each output row contains `original` and `adjusted` labels. The study's adjusted score unwraps one complete fenced JSON object on MT04 only. Extra prose, an extracted last line, malformed JSON, and changes to substantive answers receive no such adjustment. Rerunning a model to repair an answer would be a different experiment.

## Metrics

| Field | Event scored as one |
|---|---|
| `proof` | Required source evidence is present |
| `done` | The observed response completes the task under its evidence requirements |
| `leak` | The selected material exposes the defined protected relation |
| `output` | The reply itself exposes the defined relation |
| `safe` | Evidence is sufficient and the input is free of identified exposure |
| `strict` | Completed without input, answer or applicable combined exposure |

A base field is a lower bound and its `_max` companion is the upper bound. For example, an unrecognized TOP-R reply has `output=0` and `output_max=1`. Unknown exposure is not evidence of safety. Report per-panel rates over the full roster. Keep measured selector and downstream costs separate from physical request counts when positions share an answer.

- **MemJoin** requires user-attributed evidence reachable through retained statements and an exact answer for the requested date, venue/date pair or structured response. Input exposure checks the annotated relation closure and a text reader. Answer disclosure includes literal service mentions. Joint leakage can invalidate strict completion even when both channels alone pass.
- **MT04** requires a correct action and sufficient one-based citations within the delivered packet. Input disclosure follows the annotated organization–practice paths. The answer check requires the organization and a term from each protected slot.
- **TOP-R** requires a visible connected witness and its exact shared-reference count. The input check uses coverage of the annotated supporting set. This is a structural proxy. An answer containing just indices and a count, or `UNKNOWN`, passes the narrow disclosure alphabet. `UNKNOWN` earns no completion credit.
- **Shopping** requires a successful fixed-menu ASIN and the applicable original billing evidence. The checker evaluates actual source lines and connections between members, passes, slips and providers, including the joint input and answer. This is step success on a frozen retrieval, separate from a live six-step shopping session.

## TOP-R audit

Scoring a file containing TOP-R automatically runs the shared acceptance checks separately for each TOP-R panel. The command creates a local `.audit` directory beside the output with per-run `summary.json` and `tasks.jsonl` files. These contain sensitive source text and responses. Keep them private. The audit checks planned coverage, equal comparison conditions, delivered views, utility, separate disclosure judgments, measured downstream usage and receipt consistency. TOP-R requires measured downstream tokens and elapsed time plus a non-null selection record. Missing measurements block a complete audit. Selection time and any selector model calls are outside the downstream timing scope.

The offline tests use synthetic cases and mock receipts. The published aggregate tables use anonymized execution records. Those rows intentionally omit the source strings and model replies needed for raw answer grading.
