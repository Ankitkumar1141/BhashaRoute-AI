# BhashaRoute AI v2

A LoRA adapter for Qwen3.5-2B that suggests a human support queue for fictional payment complaints in English, Hindi and Roman Hinglish. It does not access bank accounts, verify fraud or initiate transactions.

## Evaluation results

We compared v1 with its original prompt and v2 with its revised prompt on the same synthetic complaints in English, Hindi and Hinglish. The figures reflect both the model and prompt changes.

| Metric | v1 | v2 |
|---|---:|---:|
| Fresh test accuracy | 85.19% (46/54) | **92.59% (50/54)** |
| Overall accuracy across 240 cases | 81.25% (195/240) | **93.75% (225/240)** |
| Unauthorized transaction detection (recall) | 60% (24/40) | **97.5% (39/40)** |

The 54 fresh cases were held out for the final comparison. The other 186 informed development or model selection. The synthetic labels were not independently verified.

Recall measures how often the model routed a reported unauthorized transaction to the correct queue. Of the 200 other complaints, v1 incorrectly flagged 5 and v2 flagged 10. A human reviewer should verify each alert.

The initial v2 release used eight single-file GitHub commits on `main`. Training and evaluation ran on free Kaggle compute.

## Use

Load `Qwen/Qwen3.5-2B` at revision `15852e8c16360a2fea060d615a32b45270f8a8fc` and attach the adapter from this directory. Use `prompt.txt` as the system message. Provide one fictional complaint as the user message. Apply the base tokenizer's chat template with thinking disabled, add a generation prompt and decode greedily with a maximum of 12 new tokens. Send unexpected responses to human review.

| Output | Reported concern |
|---|---|
| access | Sign-in trouble |
| duplicate | Repeated charge for an intended purchase |
| recipient_missing | A debit without corresponding payee credit |
| refund | A missing refund or reversal |
| review | Resolved, unclear or unrelated request |
| unauthorized | The sender disputes authorizing a transaction |

## Training

The original Adaption checkpoint trained on 1,116 adapted fictional examples. Version 2 continues training the rank-16, alpha-32 adapter on 144 targeted synthetic examples and 72 replay examples from the original seed data. One pass, 36 batches of six, AdamW learning rate 0.00004, gradient clipping at 1. Only assistant label and end-token positions contribute to the loss. Base weights stay frozen.

The adapter uses FP16 safetensors. Its SHA-256 is `7f18b6f5a0f6e6896cd69e2c1d40df6210d7d79170fda1d9d5a98b3f99bf3425`. Base weights are separate. Keep human review in place for every suggestion.

## Original v1 checkpoint

The adapter suggests one of six queues for a single fictional Hindi, English or Hinglish banking complaint. Use it for research with human review. The label unauthorized describes a reported denial and cannot establish fraud.

AutoScientist completed one epoch of supervised fine-tuning on the adapted 1,116-row dataset. The recipe used LoRA rank 16, alpha 32, zero dropout, learning rate 0.00005, cosine decay and a 0.03 warmup ratio.

Code and synthetic examples were developed with AI assistance.

### Loading and verifying the export

The training recipe names `Qwen/Qwen3.5-2B`. The local export references `togethercomputer/Qwen3.5-2B`. Check compatibility and record the exact base revision when evaluating. Use Transformers with Qwen3.5 support and PEFT to load the base and attach the adapter. Keep the prompt template and decoding settings identical for both checkpoints. Score raw responses using the comparison command in the README.

The exported `adapter_model.safetensors` contains 43,675,104 bytes. Its SHA-256 digest is `780e9434848291c430a14c4d072f76d733896ab8adda934b9e166794cfb42f3a`. The Hugging Face adapter digest matches the local export.

## Offline research models

Two multinomial logistic regression classifiers use word and character TF-IDF. Each JSON weights file contains the learned vocabulary, inverse document frequencies, class coefficients and intercepts. The code supports offline inference without sending messages or logging them. The weights were trained locally with scikit-learn. These two classifiers are separate from the AutoScientist adapter.

## Intended use

Explore how synthetic data affects a six-way banking support classification task. Use invented messages only. Each prediction requires human review.

## Reproduction

See [README.md](README.md) for the training and comparison commands. The training scripts check that exported weights reproduce scikit-learn predictions.
