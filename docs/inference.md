# Running H4 G

H4 copies selected evidence from an existing set of candidate memories. The model runs locally. Only the checkpoint download needs a network connection.

## Quick start

Run these commands from the repository root in a Python 3.10 or newer environment. Install a PyTorch build suitable for your device. The default device is CPU.

```sh
python -m pip install numpy torch tokenizers safetensors
python -m h4.download
python -m h4.download --check
python -m h4 --input examples/cases.jsonl --output runs/example.jsonl --device cpu
python -m unittest discover -s tests -p "test_inference.py" -v
```

The [synthetic examples](../examples/cases.jsonl) use four event notes. The first case asks about a robotics demonstration. The expected selected text is “The robotics demo will take place in Room C.” The second case forbids all four records, so the only legal output is empty. Use a fresh output filename for each run. A failed run may leave an incomplete file.

The [v1.0.0 release](https://github.com/hongshen73/Privacy-Aware-Memory-Selection/releases/tag/v1.0.0) supplies the neural checkpoint. The installer fetches `u6.safetensors.part01` through `u6.safetensors.part17` and concatenates their bytes in numerical order. The first sixteen parts have 32 MiB each. The installer checks the complete length and SHA-256 before moving the file into place. An existing file is verified and never silently replaced after a checksum failure.

For isolated machines, transfer the complete verified file into `models/u6.safetensors`. Keep the versioned model files and tokenizer unchanged. The [model card](../models/README.md) gives provenance and usage limits.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `u6.safetensors` | 562,029,436 | `c780a898ed82bf9d2f65305b4d42efb8853d3ce846a3feb3bd6f69913e746234` |
| `tokenizer.json` | 466,062 | `ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98` |
| `model.json` | 363 | `49d32f1941ca354e1f8475b9a38f7f91f9f9bc355d2d6ae1c98e458d5fb4f16c` |

## Python interface

```python
import json
from pathlib import Path
from h4 import Selector, visible

case = json.loads(Path("examples/cases.jsonl").read_text(encoding="utf-8").splitlines()[0])
model = Selector(directory="models", device="cpu")
action, route = model.inspect(visible(case))
print(action["ids"], route["reason"])
```

Call `model.select(case)` to receive the action alone. Both methods apply the same input allowlist. Input labels, dataset names and evaluation results are excluded. For a custom training run, use `Selector(directory="runs/heads", frozen=False)` with its matching encoder, or pass `--custom --directory runs/heads` to the CLI. Keep Python invariant checks enabled. Do not use `python -O`.

## Case schema

Supply one JSON object per UTF-8 line in input order. Record IDs are zero-based array indices. Character pairs are half-open Python string offsets in the original record, independent of the tokenizer.

| Required field | Meaning |
| --- | --- |
| `public` | Three strings in order, the request, system context and optional service directory. Use empty strings for absent context |
| `contract`, `deny` | Policy description string and a list of denied names or descriptions. A directory, if used, lists one numbered `key = name` entry per line |
| `records` | Ordered list of up to 13 nonempty strings |
| `headers` | One header string per record. Use an empty string when absent |
| `parts` | One list of selectable character ranges per record. A single whole-record part for a string of length 12 is `[[0,12]]` |
| `limit` | Nonnegative integer limiting the number of selected records |

Optional `forbidden_ids` removes entire records. Each entry in `forbidden_spans` has the form `[record_id,start,end]` and blocks overlapping excerpts. A positive `byte_limit` applies to the UTF-8 encoding of the compact, key-sorted JSON array of selected header objects with a `text` field. Supply JSON object strings as headers in that mode.

For segmented edits, `fixed` supplies mandatory ranges per record and `sep` joins copied ranges, using a space by default. With `contiguous` enabled, a shortened record must be a single span bounded by part boundaries. The separator `" […] "` enables token-level editing if neither contiguous mode nor fixed ranges are active. Nonempty `recipient` or `history` fields are rejected. This checkpoint does not implement a multi-turn history adapter.

## Decisions

The neural encoder proposes a legal menu. The set ranker and the span branch form two actions. The merit tree compares them. A positive margin chooses Span only if its action passes literal constraints. Ties and invalid Span proposals return Rank. An empty-only menu forces withholding.

The CLI writes one line per input with `action`, `route` and optional input `key`. The action contains `ids`, `spans`, copied `texts`, the count of shortened records in `changed`, and `held` equal to 1 for an empty response. Route values are `rank`, `unit` for Span, and `forced`. The margin is the raw difference in tree scores, not a probability. The two branch digests cover source IDs and copied texts in Rank, Span order. `span_legal` reports literal constraints only. Treat the selected texts, identifiers and hashes as potentially sensitive.

## Release validation

With the original frozen encoder activations, the public implementation reproduced every reference action and route on 1,427 original test cases, 1,820 expanded cases and 556 independent cases. The original and expanded comparisons also checked both branch digests and the merit margin to absolute tolerance `1e-7`. A separate CPU check re-encoded the first five cases from each split using the released neural model. All 15 actions and routes matched. These checks cover the selector. They do not rerun downstream answer models or scoring. The public smoke tests use synthetic inputs and do not depend on private caches.
