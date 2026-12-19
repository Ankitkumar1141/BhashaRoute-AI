# BhashaRoute AI model card

## Qwen3.5-2B LoRA adapter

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
