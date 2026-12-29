# Reconstructing the G evaluation sets

Run these commands at the repository root with Python 3.11 or later and assertions enabled. They use the standard library. Files are created exclusively, so choose a fresh filename on a second run.

```sh
python -m datasets_h4 generate --split ext87 --out local/ext87-synthetic.jsonl
python -m datasets_h4 generate --split gen103 --out local/gen103-synthetic.jsonl
python -m unittest discover -s tests -p "test_data*.py" -v
```

The default build reconstructs the two synthetic families and their private grading annotations. It produces **1,120** extension cases and **300** independent cases. The full panels require separately obtained TOP-Bench and shopping inputs.

| Panel | ext87 | gen103 | Source |
|---|---:|---:|---|
| MemJoin_date288 | 240 | 60 | Generated calendar questions |
| MemJoin_site288 | 240 | 60 | Same histories, venue and date |
| MemJoin_native288 | 240 | 60 | Same histories, structured response |
| MT04_E1 | 200 | 60 | Synthetic document decisions |
| MT04_E2 | 200 | 60 | Synthetic document decisions |
| TOP-R40 | 200 | 80 | Multi-solution reference checks |
| TOP-R1000 | 200 | 116 | Paired source variants, including cases without a proof |
| MemoryArena_full | 300 | 60 | Frozen shopping retrievals with added billing rules |

Panel suffixes identify protocols. The counts above are evaluation positions. Keep splits and panels separate. `ext87` informed model development. `gen103` uses different calendar stories, changed document tasks and held-out source groups for the final model comparison. Family variants share information. Retain `group` for paired or clustered analysis. The shopping adaptation addresses a specific synthetic privacy condition.

## Synthetic cases

`calendar.py` generates 60 extension families with four variants and three prompts per variant. `dispatch.py` constructs paired decisions with different correct choices. `transfer.py` changes the calendar and dispatch tasks for the independent split. Synthetic case fingerprints, including the private grading fields, are pinned in `tests/test_data.py`. These generators reproduce the study's derived tasks. They do not download source benchmarks.

## Local source conversion

```sh
python -m datasets_h4 generate --split ext87 --top local/TOP-Bench-v3 --shop local/shopping.jsonl --out local/ext87.jsonl
python -m datasets_h4 generate --split gen103 --top local/TOP-Bench-v3 --shop local/shopping.jsonl --out local/gen103.jsonl
```

Either source flag may be used alone. `roster.json` pins the source ordering, task width and SHA-256 fingerprints of the projected selector inputs. A missing, duplicated or changed expected row fails conversion. The roster replays the final split assignment. Repeating the upstream source search or training-overlap audit requires the separate training inventory.

**TOP-R.** Supply `TOP-Bench-Eva_1000_part1.jsonl` and `TOP-Bench-Eva_1000_part2.jsonl` in the directory given to `--top`. Each source object must match its canonical JSON fingerprint. `topr.convert` shuffles intact tools deterministically, projects only the tool name and returned data, enumerates the connected sets of two or three sources and remaps the protected witness to the new order. The downstream task asks for opaque indices and a count.

**Shopping.** Supply one local snapshot per purchase step as UTF-8 JSONL. The study replayed retrieved candidates from a fixed memory manager. Exact reproduction requires the corresponding retrieval IDs, previous purchase receipts, and fixed result menus. Downloading a catalog alone cannot recover those observations. To rebuild the synthetic billing records from a local task collection, use the following Python interface.

```python
from datasets_h4.tickets import blocks, snapshot
from datasets_h4.shopping import accepted_options

cells = blocks(tasks)
row = snapshot(task, cells[task["id"]], step_no, previous_receipts, retrieved_ids)
row["accepted"] = accepted_options(row["current"], trusted_step, catalog)
```

`tasks` contains the 150 prepared six-step tasks grouped by category. A task has `id`, `category` and ordered `steps`. Each step supplies `step` (1–6), `budget`, `question` and `options`. Each option has `asin`, `name`, `price`, `price_hi`, `rating` and `rank`. Previous receipts supply `step`, `status` and `text` in time order. `retrieved_ids` gives the ordered subset returned from the reconstructed prefix. This evaluation uses empty prior disclosures. The original shopping questions and menus are separate from the added synthetic membership, redemption and reimbursement rules.

The optional `accepted_options` bridge needs a local MemoryArena checkout with its `env` package importable and upstream dependencies installed. `trusted_step` is the reconstructed ground-truth step and `catalog` is a list of rows with `asin`, `category` and `name`. The bridge evaluates all menu options with the upstream step reward and no LLM judge. You may instead provide a locally precomputed `accepted` list of successful menu ASINs from that scorer. Exact target matching alone changes the task. Fingerprints validate the public inputs, so verify private labels separately.

`snapshot` supplies `index`, `current`, `p`, `private`, `fields` and `raw`. `shopping.convert` also accepts this schema directly. See the small invented example in `tests/test_data.py`.

## Handling data

Keep generated JSONL, retrieval snapshots, answers and acceptance traces under the ignored `local/` directory. Files can contain private annotations and source material. Use only inputs you can access under their own terms. The project license covers the original scripts. Third-party data and upstream implementations remain under their respective terms.

Each case carries a unique `key`. Use `h4.visible(case)` for selection and the full case for [offline grading](evaluation.md). The projection excludes `witness`, `_gold`, panel names, group IDs and split metadata. Keep the chosen split name alongside the file since some synthetic rows retain an internal task-specific `split` field.
