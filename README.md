# BhashaRoute

This prototype routes short support requests written in English, Roman Hinglish or Devanagari Hindi. It returns a queue label for a human reviewer. It cannot verify payments or authorize actions.

## Trained Qwen3.5-2B adapter

Adaption AutoScientist completed 23 of 23 supervised fine-tuning steps in one epoch. The adapted dataset contained 1,116 fictional complaints. Each original prompt was paired with its enhanced completion. Both additional data expansion settings were zero.

The final logged training loss was **0.01467** and the final evaluation loss was **0.06049**. The lowest recorded evaluation loss was **0.02628** at step 11. These values measure token prediction loss. The classification scores below belong to the two local baselines. An independent comparison is needed to establish whether the adapter improves on the base model.

Download the LoRA adapter from [Hugging Face](https://huggingface.co/Ankitkumar1141/adaption_payment_issue_classifier) or [Kaggle](https://www.kaggle.com/models/ankitkumar1141/bhasharoute-ai). The adapter needs compatible Qwen3.5-2B base weights. See the [model card](MODEL_CARD.md) for checkpoint details and limitations.

## Try a fictional complaint with the offline baseline

Run `python route.py` from the repository root. The bundled weights work offline with Python alone.

~~~text
Synthetic message: same bill ka paisa do baar kata
duplicate
~~~

The [model card](MODEL_CARD.md) also details both local classifiers. The seed model performed better on the harder evaluation set, so it remains the default. Use only fictional messages.

| Label | Trigger |
|---|---|
| unauthorized | The sender disowns a transaction. This takes priority over the other intents. |
| recipient_missing | A debit occurred and the intended recipient received nothing. |
| duplicate | A single purchase resulted in multiple charges. |
| refund | A reversal or refund is missing. |
| access | Login, password or sign-in code problem. |
| review | Ambiguous request or a different topic. |

## Reproduce the local experiment

Run with Python 3.13 and scikit-learn 1.9.0 from the project directory.

~~~sh
python -m pip install -r requirements.txt
python train.py
python flat.py
python expand.py
python train.py
python challenge.py
python probe.py --expanded
python evaluate.py
~~~

The AI-generated synthetic seed set has 12 items per label. The separate synthetic test set has four per label. The script checks exact overlap, exports train.jsonl and unlabeled questions.jsonl, and writes scores and mistakes to metrics.json. Keep test.txt and questions.jsonl out of training and augmentation.

| Local logistic regression features | Correct | Macro F1 |
|---|---:|---:|
| Word TF-IDF | 17/24 | 0.702 |
| Word and character TF-IDF | 19/24 | 0.772 |
| Same features, expanded training set | 23/24 | 0.958 |

The first training pass creates the seed files. The flat exporter pairs each seed with a greeting variant. The expansion script adds 972 controlled template variations and shuffles with a fixed seed. The second training pass exports both local models. The 1,116 synthetic rows contain 186 examples per class. Shared templates reduce effective diversity. These are training rows, not 1,116 independent customer reports.

The 24 cases informed the expansion strategy and should be treated as development data. A separate 36-case synthetic stress test written after freezing both models includes negation, spelling variation, resolved issues and overlapping intents. The seed classifier scored 24/36 (macro F1 0.639) and the expanded one scored 22/36 (0.609). Both detected only three of six unauthorized cases. Expansion did not reliably improve generalization. The test author also designed the training examples, so independent evaluation is still needed.

Use `python route.py --expanded` to try the expanded weights offline. Neither model is suitable for live financial decisions or autonomous routing.

These small synthetic results cannot establish performance on real queries. To compare other checkpoints, run each on the same 60 prompts in `evaluation_inputs.jsonl`. Keep that file out of training. Write one JSON object per line per checkpoint, for example `{"id":0,"prediction":"recipient_missing"}`. Run `python evaluate.py --base private/base.jsonl --candidate private/candidate.jsonl` for separate development and stress scores. Extra prose counts as an error. Missing or duplicate IDs cause the evaluation to stop.

## Dataset findings and robustness

Adaption Visualize reported 12 seed messages per class, four using Devanagari and eight using Latin script, with no duplicate user messages or invalid labels. The preliminary automatic language tags incorrectly included Portuguese. Script counts were checked separately.

Run `python probe.py` to verify the counts and test sensitivity to neutral greetings. Median user message lengths ranged from 18.5 characters for review to 48 for recipient_missing. Adding an English introduction changed five of 24 local predictions and lowered accuracy to 16/24. A Roman Hinglish introduction changed six predictions while accuracy stayed at 19/24. The Devanagari introduction changed none. These edits change vocabulary and script as well as length, so they do not isolate a causal effect of length. Use short and long variants in each class for future training.

## Privacy and review

Run `python route.py` to test the exported local classifier with a fictional message such as "same bill ka paisa do baar kata". Inference uses the Python standard library and local_weights.json. The training script checks predictions against scikit-learn across all 96 examples. This classifier can assign an incorrect queue even to unfamiliar inputs.

Run `python audit.py train.jsonl` for aggregate counts and basic identifier, overlap and duplicate checks. Manual review remains necessary for names and subtle identifiers.

Use fictional examples only. Exclude personal details, contact information, credentials and transaction identifiers. Check generated data for privacy, repeated examples, test overlap, ambiguous labels and language balance before training. Keep raw platform exports private. Review every suspected unauthorized transaction with a human.
