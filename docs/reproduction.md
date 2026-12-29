# Recomputing the results

Use Python 3.11 or 3.12 from the repository root. The table builder and SVG figure use only the standard library. The statistical analysis needs NumPy. All three commands run offline. The bundled outputs are in [results](../results). The commands below create a separate copy in `outputs/`.

```sh
python -m analysis.tables
python -m analysis.plot
python -m analysis.paired
python -m unittest discover -s tests -p "test_tables.py" -v
```

## What the records represent

The seven [record files](../records) contain 42,546 method-by-case observations, including repeated controls across analyses. A position may reuse an existing downstream answer. The count does not measure independent samples or network calls. Rows carry pseudonymous indices and numeric outcomes without the prompt, source memories, answers or upstream user IDs. They support recomputing summaries. Independent regrading requires authorized local inputs and actual answer receipts.

| Files | Positions | Interpretation |
|---|---:|---|
| `extension_*.csv.gz` | 29,120 | 1,820 cases × four selectors × four readers. This split informed development |
| `holdout_qwen.csv.gz` | 2,224 | 556 cases across 238 source groups × four selectors. Constructed after freezing G |
| `branches.csv.gz` | 5,742 | 1,820 × three observed policies plus 282 empty-span outcomes |
| `composition.csv.gz` | 5,460 | 1,820 × three policies on the extension |

Each comparison pairs the same cases in each panel and reader. The independent set uses only the main comparison. No independent ablation is included. MemJoin variants reuse trajectories. TOP-R names refer to task protocols. Shopping evaluates a retrieval adaptation with synthetic privacy conditions. Keep its interpretation separate from supplied-candidate tasks. See the [panel counts and construction](datasets.md).

- `case` and `group` are local integer identifiers. Use groups for resampling. Avoid cross-file joins by row number. Within a case, `equal` identifies identical action, executor prompt and answer combinations.
- `strict`, `done`, `proof`, `leak`, `output` and the derived `safe` use the [panel-specific scoring definitions](evaluation.md). The table builder checks the lower and upper bounds (`_max`) coincide on these records. Rates use all positions in each reported subset. Lower disclosure rates are preferable.
- `it`, `ot`, `select_it`, `select_ot` are input and output tokens for the downstream reader and LLM selection stage. The total is the sum of these four columns, charged per position. It excludes local selector compute. Per-success cost is blank for zero successes. `records`, `edited` and `empty` describe the delivered material.
- [main.csv](../results/main.csv) uses one format correction. If the entire MT04 answer is a single fenced JSON object, the grader removes only the enclosing fence. `fence` flags the change and `adjusted_*` supplies the resulting labels. [main_raw.csv](../results/main_raw.csv) keeps the original strict parser. For Gemma with G the change moves both MT04 panels from 0/200 to 146/200 strict successes. No answer was regenerated for this correction.

## Controls and diagnostics

The four main selectors are G, Qwen selection, a general rule and Raw. A reader is the downstream model, so a row with reader `muse` and method `qwen` describes Muse answering from Qwen-selected material. The four readers are Qwen3.8-27B, GPT-5.6-Luna, Gemma 4-31B-IT and Muse-Glimmer-30B.

[Branch ablations](../results/ablations.csv) use Rank Only, Span Only, Random Choice, G and Oracle Choice. In `branches_pure`, an illegal span produces an empty delivery. In `branches_legal` it falls back to Rank. Random is an exact 50/50 expectation, so totals may be fractional. Oracle uses the observed strict outcome and chooses Rank on ties. Its non-strict metrics depend on that tie convention. It is a hindsight bound.

[Gate counts](../results/gate.csv) distinguish 1,441 legal, distinct choices from 282 blocked spans, 32 single-option pools and 65 legal pairs with equal outputs. The 78 overrides are a subset of blocked cases. Only legal choices whose strict outcomes differ are decisive. Accuracy is hits divided by decisive cases. The gap counts missed strict successes.

The composition contrast compares joint set scoring (`rank`) against the sum of individual scores (`item`) with both span selection and branch choice disabled. It uses the same frozen ranker, legal candidates and number of records. The item scorer uses empty and singleton proposals, inheriting the number of records chosen by Rank. G is shown for reference. `multi` requires at least two records and two allowed alternatives. `length` further requires absolute input-token difference at most 10% of Rank's input. These subsets are diagnostic. The all-case set score increases strict completion on all eight panels and input exposure on six.

## Paired uncertainty

[paired.csv](../results/paired.csv) reports method minus reference in percentage points. Wins and losses count higher and lower metric values, respectively, even for disclosure. The 95% percentile interval resamples whole source groups with replacement 5,000 times and weights cases equally within each draw. The file records the seed per panel. Inference is omitted for fewer than ten groups or an effective group count below eight (squared total size divided by the sum of squared group sizes).

The additional two-sided paired sign-flip test assumes independent, sign-exchangeable group contrasts under the null. It enumerates all signs for up to 14 nonzero groups. Otherwise it draws 20,000 sign vectors with a plus-one correction. These exploratory p-values have no multiplicity correction. They do not establish simultaneous superiority, privacy protection or non-inferiority.
