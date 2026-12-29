# Privacy-Aware Memory Selection

**Which parts of a memory history should an assistant pass to a downstream model?** A set of notes can support a task and also reveal a protected relationship when read together. Given a request, a disclosure policy and up to 13 candidate records, the selector returns source IDs, character ranges and the exact text to deliver. It can withhold everything.

This repository publishes the **frozen G** selector. A shared encoder supplies features for ranking whole-record sets and selecting shorter spans. A learned decision tree ensemble compares the two proposals. A hard constraint can rule out the span proposal. The selector runs locally and the downstream answer model is separate. The Python package retains the internal name `h4`.

[Model card](models/README.md) · [Inference](docs/inference.md) · [Training](docs/training.md) · [Datasets](docs/datasets.md) · [Evaluation](docs/evaluation.md) · [Reproduction](docs/reproduction.md)

## Reproduce the tables offline

Clone the repository and use Python 3.11 or 3.12. The two analysis commands run offline with the standard library. They verify the anonymized records and write the tables and figure to `outputs/`. No GPU or weights are needed.

```sh
git clone https://github.com/hongshen73/Privacy-Aware-Memory-Selection.git
cd Privacy-Aware-Memory-Selection
python -m analysis.tables
python -m analysis.plot
```

![Qwen reader results on extension and independent cases](results/comparison.svg)

Green columns show strict safe completion. A success requires completing the task with sufficient evidence while avoiding annotated disclosure in the material, answer and applicable joint checks. Blue columns show task completion alone. All rates are percentages. Each row has its own denominator.

With Qwen answering the 556 independent tasks, G achieved more strict successes than Qwen selection on six panels, tied on one and trailed on one. Task completion fell by more than two percentage points on four panels. The extension informed development. The independent set was built after G was frozen. These results concern specific risk definitions and cannot establish general privacy guarantees.

| Research question | Recomputed results |
|---|---|
| How do G, Qwen selection, general rules and Raw compare across readers? | [Main table](results/main.csv) · [Original parsing](results/main_raw.csv) |
| How much do whole records and spans contribute? | [Rank, Span, Random, G and Oracle](results/ablations.csv) · [Gate and branch overlap](results/gate.csv) |
| Does scoring a set help at the same record count? | [Composition rows](results/ablations.csv) · [Design and limitations](docs/reproduction.md) |
| How uncertain are the paired differences? | [Group bootstrap intervals and sign-flip tests](results/paired.csv) |

The main table accepts a single enclosing JSON fence on MT04. The original parser rejects it. Both versions are included because this materially changes the Gemma scores. All ablations use Qwen on the extension only.

## Run the selector

In a fresh Python environment, install the dependencies and download the [versioned checkpoint](https://github.com/hongshen73/Privacy-Aware-Memory-Selection/releases/tag/v1.0.0). The installer joins the 17 parts and verifies the full SHA-256. The output file should be new.

```sh
python -m pip install -r requirements.txt
python -m h4.download
python -m h4 --input examples/cases.jsonl --output runs/example.jsonl --device cpu
```

The [examples](examples/cases.jsonl) exercise selection of a room announcement and withholding when every record is forbidden. The [inference guide](docs/inference.md) explains the input schema and Python interface.

## Run the checks and statistical analysis

```sh
python -m unittest discover -s tests -v
python -m training.smoke
python -m analysis.paired
```

The [data builders](datasets_h4) generate 1,420 synthetic cases across the two splits and convert authorized local TOP-Bench and shopping snapshots. The [scorers](evaluation) accept locally recorded answers. The [42,546 anonymized rows](records) support analysis without disclosing prompts, original answers or retrieval histories. These include reused observations across comparisons. They are not a count of unique model calls.

The [training code](training) supports fine-tuning and refitting the tree heads. Original supervision, teacher outputs, source datasets and the pretraining checkpoint used before G are excluded. Rebuilding the published weights from scratch requires those additional inputs.

## Terms

Original source code is under the [MIT License](LICENSE). The released checkpoint is for research use. See the [model card](models/README.md) for upstream attribution, modifications and limitations. Third-party data and components retain their respective terms.

## 中文说明

本仓库仅发布冻结版 G。模型从候选记忆中选取完整记录或片段，尽量保留完成任务所需的证据，同时减少多条记忆组合后产生的隐私披露。运行 `python -m analysis.tables` 即可离线复算主表和消融结果。扩展集用于开发，独立测试集只做主方法对照。购物任务使用固定检索结果和额外构造的隐私条件，结论限于该适配环境。
