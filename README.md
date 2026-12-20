# BhashaRoute AI v2

This prototype routes short support requests written in English, Roman Hinglish or Devanagari Hindi. It returns a queue label for a human reviewer. It cannot verify payments or authorize actions.

## Routing API and monitoring

The FastAPI service returns a suggested queue, the active model and a required human-review flag. The default Docker Compose stack runs the expanded CPU classifier for integration testing. **The v2 evaluation results below apply only to the Qwen adapter.** Publishing the files does not start a public API.

### Run the local CPU check

Install Python 3.13 and Docker Compose. From the repository root, run the following commands. On Linux, grant the container users read access to the generated tokens as described in the [deployment guide](DEPLOYMENT.md#cpu-integration-check) before starting Compose.

~~~sh
python init_tokens.py
docker compose -p bhasharoute-check up -d --build --wait
python smoke_api.py baseline --monitoring
~~~

| Endpoint | Access | Purpose |
|---|---|---|
| `POST /v1/classify` | Routing bearer token | Classify one fictional message |
| `GET /livez` | Local | Check that the process responds |
| `GET /readyz` | Local | Check that the model is available |
| `GET /metrics` | Separate metrics bearer token | Expose aggregate counters and latency to Prometheus |

The API listens on `127.0.0.1:8000`. Send JSON such as `{"message":"same bill ka paisa do baar kata"}`. See the [authenticated Python example](DEPLOYMENT.md#http-contract). The CPU response for that example is

~~~json
{"label":"duplicate","model":"baseline","human_review_required":true}
~~~

The default limit is 60 authenticated classification attempts per minute per worker. Prometheus listens on `127.0.0.1:9090` and checks availability, stalled inference, invalid labels and rejected traffic. Alerts are visible locally. External notifications require a destination.

### Run the v2 adapter

The adapter contains learned updates to Qwen3.5-2B. Supply the matching base snapshot separately. The current v2 loader uses CUDA and FP16, so the [v2 Compose configuration](compose.v2.yaml) requests an NVIDIA GPU. It fails startup if the model cannot load. A CPU implementation of v2 would need separate validation.

Follow the [GPU deployment instructions](DEPLOYMENT.md#gpu-deployment) and confirm that responses report `"model":"v2"`. Keep both services on loopback. For remote clients, terminate HTTPS at a trusted gateway to protect bearer tokens and message content in transit.

Stop the CPU test stack with `docker compose -p bhasharoute-check down`.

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

## Version 2

The [v2 folder](v2/) includes the trained FP16 LoRA weights, configuration, system prompt and 144 targeted training examples. The base model is separate. The adapter suggests a queue for a human reviewer. Use fictional messages only.

Load the adapter with the base revision and decoding settings in the [model card](MODEL_CARD.md). Use [prompt.txt](v2/prompt.txt) for v2. The offline examples below run separate CPU classifiers.

To repeat the training run on a CUDA GPU, install PyTorch, Transformers 5.20.2 with Qwen3.5 support, Accelerate, Hugging Face Hub and safetensors. From the project root run the following command, replacing MODEL_REPO with the Hugging Face repository ID linked below.

~~~sh
python train_v2.py MODEL_REPO
~~~

The script downloads the pinned v1 adapter and base model and trains on 144 targeted examples plus 72 original seed examples. It writes a new adapter to a fresh private/retrained-v2 directory. Do not use the evaluation inputs for training.

## Original training and downloads

Adaption AutoScientist completed 23 of 23 supervised fine-tuning steps in one epoch. The adapted dataset contained 1,116 fictional complaints. Each original prompt was paired with its enhanced completion. Both additional data expansion settings were zero.

Download the LoRA adapter from [Hugging Face](https://huggingface.co/Ankitkumar1141/adaption_payment_issue_classifier) or [Kaggle](https://www.kaggle.com/models/ankitkumar1141/bhasharoute-ai). The adapter needs compatible Qwen3.5-2B base weights. See the [model card](MODEL_CARD.md) for checkpoint details.

## Try a fictional complaint with the offline baseline

Run `python route.py` from the repository root. The bundled weights work offline with Python alone.

~~~text
Synthetic message: same bill ka paisa do baar kata
duplicate
~~~

The [model card](MODEL_CARD.md) also details both local classifiers. The seed model is the default. Use only fictional messages.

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

The AI-generated synthetic seed set has 12 items per label. The separate synthetic test set has four per label. The script checks exact overlap, exports train.jsonl and unlabeled questions.jsonl, and writes a local report. Keep test.txt and questions.jsonl out of training and augmentation.

The first training pass creates the seed files. The flat exporter pairs each seed with a greeting variant. The expansion script adds 972 controlled template variations and shuffles with a fixed seed. The second training pass exports both local models. The 1,116 synthetic rows contain 186 examples per class.

The 24 cases informed the expansion strategy and should be treated as development data. A separate 36-case synthetic stress test written after freezing both models includes negation, spelling variation, resolved issues and overlapping intents.

Use `python route.py --expanded` to try the expanded weights offline. Use human review for all routing decisions.

To compare other checkpoints, run each on the same 60 prompts in `evaluation_inputs.jsonl`. Keep that file out of training. Write one JSON object per line per checkpoint, for example `{"id":0,"prediction":"recipient_missing"}`. Run `python evaluate.py --base private/base.jsonl --candidate private/candidate.jsonl` for separate development and stress scores. Extra prose counts as an error. Missing or duplicate IDs cause the evaluation to stop.

## Dataset findings and robustness

Adaption Visualize reported 12 seed messages per class, four using Devanagari and eight using Latin script, with no duplicate user messages or invalid labels. The preliminary automatic language tags incorrectly included Portuguese. Script counts were checked separately.

Run `python probe.py` to verify the counts and test sensitivity to neutral greetings. Median user message lengths ranged from 18.5 characters for review to 48 for recipient_missing.

## Privacy and review

Run `python route.py` to test the exported local classifier with a fictional message such as "same bill ka paisa do baar kata". Inference uses the Python standard library and local_weights.json. The training script checks predictions against scikit-learn across all 96 examples.

Run `python audit.py train.jsonl` for aggregate counts and basic identifier, overlap and duplicate checks. Manual review remains necessary for names and subtle identifiers.

Use fictional examples only. Exclude personal details, contact information, credentials and transaction identifiers. Check generated data for privacy, repeated examples, test overlap, ambiguous labels and language balance before training. Keep raw platform exports private. Review every suspected unauthorized transaction with a human.
