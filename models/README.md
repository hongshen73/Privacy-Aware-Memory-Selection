# H4 G model card

This research checkpoint selects source records or spans from an existing candidate pool. It supports at most 13 records and may withhold all evidence. It does not retrieve memories or generate answers. The [inference guide](../docs/inference.md) describes how to run the model and interpret its outputs.

## Contents and provenance

| Artifact | Contents |
| --- | --- |
| [manifest.json](manifest.json) | Frozen neural checkpoint metadata, epoch, parameter count and checksums |
| `u6.safetensors` | 140,495,803 neural parameters plus calibration values. Download with `python -m h4.download` from the repository root |
| [tokenizer.json](tokenizer.json) | Unmodified BERT tokenizer |
| [model.json](model.json) | Fingerprints of the neural checkpoint, tree bundle and two lexical tables |
| [trees.gz](trees.gz) | Gzip-compressed JSON numeric trees for set ranking, unit classification, piece scoring and branch choice |
| [vocab.json](vocab.json) | 8,337 normalized token types appearing in at least four distinct fit examples |
| [terms.json](terms.json) | The 120 most frequent prompt terms and 152 most frequent record-unit terms on the fit split |

The [original BERT model](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594) is by Google Research. The original pretrained model file had SHA-256 `68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3`. The tokenizer is unchanged at Git blob `949a6f013d67eb8a5b4b5b46026217b888021b88`. The upstream [model card](https://huggingface.co/google-bert/bert-base-uncased/blob/86b5e0934494bd15c9632b12f734a8a67f723594/README.md) identifies the [Apache License 2.0](../THIRD_PARTY/BERT-APACHE-2.0.txt).

**Changes to the pretrained model.** The H4 authors adapted the backbone through intermediate evidence and subset training, fine-tuned its parameters, added proposal and scoring modules, and exported a single joint checkpoint. The final artifact includes the adapted BERT weights. It requires no independent base model download. The tree models and frequency tables were trained separately.

Earlier evidence training used [MuSiQue](https://github.com/StonyBrookNLP/musique), [SciFact](https://github.com/allenai/scifact) and [PersonaMem-v2](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v2) alongside project examples. Subsequent adaptation used project training examples and recorded action outcomes. See the [training guide](../docs/training.md) for available training objectives and dependencies. Raw training corpora, example-level labels and intermediate checkpoints are excluded from this model directory.

## Use and limitations

The checkpoint manifest marks the released model for research only. The repository source-code license does not relicense these artifacts or upstream datasets. Review the terms of source materials before reuse.

Learned authorization and privacy signals can miss disclosures. A passing literal constraint check does not establish that a recipient is entitled to see the selected content. Inputs and outputs may be sensitive. The published lexical tables contain individual training tokens and aggregate feature identifiers. No formal differential privacy or protection against memorization is claimed.
