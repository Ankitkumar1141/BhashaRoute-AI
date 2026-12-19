# BhashaRoute • local research models

## What these files contain

Two multinomial logistic regression classifiers use word and character TF-IDF. Each JSON weights file contains the learned vocabulary, inverse document frequencies, class coefficients and intercepts. The code supports offline inference without sending messages or logging them. The weights were trained locally with scikit-learn. Adaption AutoScientist results are pending and are excluded from this comparison.

## Intended use

Explore how synthetic data affects a six-way banking support classification task. Use invented messages only. Each prediction requires human review. The classifier always chooses a label, even for entirely unfamiliar text. It cannot determine whether an actual transaction was authorized.

## Evaluation

| Model | Training rows | Development accuracy | Stress accuracy | Stress macro F1 |
|---|---:|---:|---:|---:|
| local_weights.json | 72 | 19/24 | 24/36 | 0.639 |
| expanded_weights.json | 1,116 | 23/24 | 22/36 | 0.609 |

Both models missed three of six disowned transactions on the stress set. Neither should handle customer cases autonomously. The expanded model learned common phrasings but performed worse on the second set. These small, synthetic samples do not estimate real-world accuracy.

## Reproduction

See README.md for commands. Use challenge_metrics.json for per-label precision, recall, F1 and zero-based error indices. The training scripts check that exported weights reproduce scikit-learn predictions.
