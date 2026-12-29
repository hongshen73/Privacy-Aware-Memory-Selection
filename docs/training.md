# Training H4 G

This package supports adaptation of the released G checkpoint and fitting its tree heads from local labels. It includes the training objectives, batching, optimizer, synthetic title generator, head fitting and export code. The initial neural checkpoint used before G, the historical observation bank, teacher outputs and restricted training data are excluded. An exact rebuild of the published weights from scratch requires those inputs. Locally trained outputs should be evaluated separately.

## Offline checks

Run from the repository root with the inference dependencies installed. Tree fitting also needs scikit-learn and threadpoolctl. The exporter reads numeric histogram nodes through scikit-learn's internal API. The CPU smoke check was tested with scikit-learn 1.5.1 and NumPy 1.26.4. Use a compatible SciPy build. Run Python without `-O` to preserve numerical checks.

```sh
python -m pip install "scikit-learn==1.5.1" threadpoolctl
python -m unittest discover -s tests -p "test_training*.py" -v
python -m training.smoke
```

The tests check synthetic title partitions, masked observations, span weights and gradient flow through the training-only comparison heads using synthetic activations. The smoke check fits tiny numeric examples on CPU and compares all four exported estimators against the portable runtime. Neither command needs neural weights. Neither measures benchmark performance.

## Refit the title component

Place the complete G bundle in `models/` as described in the main README. Each command below requires a new output path. Custom models load with `h4.Selector(directory="runs/titles", frozen=False)`. The standard loader continues to check the published hashes.

```sh
python -m training titles --base models --output runs/titles
```

This stage runs entirely on generated titles. It verifies the G rank ensemble, retains its first 141 trees and restores their pre-addition intercept of `0.11620295340110198` to avoid adding the title intercept twice. The final four trees use columns 24, 25, 27, 31, 32 and 33 of the 698-dimensional feature vector. The generator uses seed `955500 + task_index`. The fit partition contains 1,800 tasks and 54,545 proposals. Development uses 300 tasks and 9,164 proposals from separate title domains. The printed scores refer only to the title component. Python and library versions may change tree fits.

## Adapt the encoder

```sh
python -m training encoder --input fit.jsonl --base models --output runs/encoder --device cuda --epochs 7
```

For a small local check, select `--device cpu --epochs 1`. The following fabricated example illustrates the JSONL schema. Each input line is one object.

```json
{"split":"fit","group":"demo","public_input":{"public":["Which item?","",""],"deny":[],"contract":"","records":["Item number six","Review pending"],"headers":["A","B"],"parts":[[[0,15]],[[0,14]]],"limit":1},"actions":[{"ids":[0],"texts":["Item number six"]},{"ids":[1],"texts":["Review pending"]}],"labels":[[1,1,0,1,0,1,0],[0,1,0,0,0,0,0]]}
```

Use the public selector schema, original zero-based record indices and exact visible action texts. Labels in order are evidence sufficiency, permission, input risk, completion, answer disclosure, strict completion and an edit indicator. Use `-1` for unobserved values. Optional `real` counts the leading observed actions. Mask all three execution outcomes on remaining structural alternatives. Group related examples before splitting and exclude test and development groups. Optional `cf` marks contrasts (`span` for edits) with a relative weight of 0.35. Token supervision in `words` takes rows of record index, token offset in the encoded record, keep bit and edited bit. Optional `bindings` lists record-index paths, terminal index and service index as triples. Empty lists give no explicit token or binding supervision.

G used eight epochs and the selected encoder came from epoch seven. Training uses seed 6701, AdamW with weight decay 0.01, gradient clipping at 1, a cosine schedule and a 25-step warmup at epochs 1 and 3. The initial two epochs update the six readouts and auxiliary comparison module. Starting with epoch three, further context and extraction layers, the pooler and encoder layers 8–11 are unfrozen. Peak learning rates are 0.00035 for new parameters, 0.000025 for readouts and 0.000002 for pretrained transformer layers. The adaptation command starts from G, reinitializes the training-only comparison module and keeps the supplied calibration. It saves the requested epoch. Export drops the auxiliary module's 333,254 parameters. The resulting encoder has 140,495,803 parameters.

## Fit the tree heads

```sh
python -m training heads --base models --input training_pack --output runs/heads
```

Supply six NumPy archives without object arrays. Each must contain `split=np.array("fit")`. For an adapted encoder, generate features with that checkpoint and set `--base runs/encoder`. Recover public features with `training.features.proposals(selector, public_input)` and `training.features.fragments(selector, public_input, reference)`. The reference supplies `ids` and per-record character `spans`. Outcomes and teacher annotations must be provided independently. Single-choice menus can be skipped.

| File | Arrays |
| --- | --- |
| rank.npz | `x[N,698]`, `y[N,8]`, `lens[M]`, `group[M]` |
| key.npz and chain.npz | Each has `x[N,698]`, `y[N,5]`, `lens[M]` |
| unit.npz | `x[N,814]`, `y[N]` with drop, full, edit classes 0–2, positive `w[N]` |
| pieces.npz | `x[N,457]`, binary keep `y[N]`, positive `w[N]` |
| pairs.npz | `x[M,2,331]`, `y[M,2,9]`, `src[M]`, `base[M]`, `valid[M]`, `distinct[M]` |

Use float32 features and labels for menu and pair data, integer fragment classes, integer menu lengths and Unicode strings. Each menu occupies consecutive rows. The lengths sum to N. Use `training.trees.digest([source, group_id])` for each group key. Ensure all three folds occur. Use `rank_x` before title augmentation. For new data keep the six title columns constant in rank and correction arrays, since the final four trees own those columns.

- Rank labels are teacher similarity, proof, input risk, completion, strict completion, answer disclosure, reference choice and exact teacher match. Unknown binary observations use `-1`. Use grouped three-fold mining to reweight difficult comparisons. The original fit used 24,089 menus.
- Key and chain labels are proof, risk, fraction of required evidence covered, extra record count and selected record count. Supply full menus. Sampling, anchor preservation and fitting of 80 residual rounds after the first 65 occur inside the command. G used 2,560 key and 2,400 chain menus. The title stage replaces the final four rounds.
- Fragment weights use inverse square-root packet normalization and emphasize within-record boundary changes. Optional `use_teacher=True` upweights previous errors. Alternatively, pass `chain` priorities of 0.70 for assistant context, 2.30 for the root link, 1.95 for other required links, 1.45 for location evidence and 1.00 otherwise. Hyperparameters are in [fragments.json](../training/fragments.json).
- The merit pair order is Rank then Span. Pair labels contain the first six rank fields followed by exact teacher match, selected count and text length in characters. Set `base` to the teacher branch index, `valid` to Span legality and `distinct` to whether the two final actions differ. Source tags `new`, `original` and other strings affect training weights only. The 115-round merit classifier learned from 19,520 legal distinct pairs. Hard exclusions and identical returns have no learned selection target.

Inspect [trees.py](../training/trees.py) for the exact coefficients and [loss.py](../training/loss.py) for masked neural objectives. Keep all local inputs and outputs outside the published model directory.
