<div align="center">

# BhashaRoute AI

**One banking complaint in English, Hindi or Hinglish. One suggested support queue.**

[![Routing service checks](https://github.com/Ankitkumar1141/BhashaRoute-AI/actions/workflows/service.yml/badge.svg?branch=main)](https://github.com/Ankitkumar1141/BhashaRoute-AI/actions/workflows/service.yml)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-v2-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Ankitkumar1141/adaption_payment_issue_classifier)
[![Kaggle](https://img.shields.io/badge/Kaggle-v2-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/models/ankitkumar1141/bhasharoute-ai)

[Try it offline](#try-it-offline) · [Run the API](#routing-api-and-monitoring) · [See results](#evaluation-results) · [Model card](MODEL_CARD.md)

</div>

> “I paid once but was charged twice.” → `duplicate`<br>
> “I never approved either payment.” → `unauthorized`

Both messages mention two charges. The difference is whether the sender approved a payment. BhashaRoute suggests where to send the complaint, and a support agent reviews the decision.

## Try it offline

From the project folder, run this command with Python 3.13. The CPU classifier is included, so you can try it without a GPU, API key or extra packages.

```sh
python route.py --expanded
```

Paste any fictional example below at the prompt. **Keep names, account numbers, passwords and transaction IDs out of the demo.**

| Try typing | Suggested queue | What needs attention |
|---|---|---|
| same bill ka paisa do baar kata | `duplicate` | One bill, two charges |
| Maine ye payment nahi kiya | `unauthorized` | The sender denies making the payment |
| पैसे कट गए पर दुकानदार को नहीं मिले | `recipient_missing` | The shopkeeper never received the money |
| My refund is still pending | `refund` | A refund or reversal is overdue |
| मेरा लॉगिन बंद है | `access` | The customer cannot sign in |
| How do I get a cheque book? | `review` | A general request needs a person |

## Routing API and monitoring

Choose the setup that fits your goal. The `model` field in each response tells you which classifier answered.

| Goal | What runs | What you need |
|---|---|---|
| Test API requests and monitoring | `baseline` · Same CPU classifier as the demo | Python and Docker Compose |
| Run the [v2 adapter](v2/) | `v2` · Fine-tuned Qwen3.5-2B | Matching base weights and an NVIDIA GPU for the current loader |

The adapter contains the changes learned during training. The [GPU setup guide](DEPLOYMENT.md#gpu-deployment) explains how to supply the base model and verify that v2 is running.

<details>
<summary><strong>Start the local API and Prometheus</strong></summary>

Run these commands from the project root. On Linux, check [token file permissions](DEPLOYMENT.md#cpu-integration-check) after generating the tokens and before starting Docker.

```sh
python init_tokens.py
docker compose -p bhasharoute-check up -d --build --wait
python smoke_api.py baseline --monitoring
```

Follow the [authenticated request example](DEPLOYMENT.md#http-contract) to send `{"message":"same bill ka paisa do baar kata"}` to `POST /v1/classify` on `http://127.0.0.1:8000`.

```json
{
  "label": "duplicate",
  "model": "baseline",
  "human_review_required": true
}
```

Check `/livez` for process health and `/readyz` for model availability. Prometheus uses a separate token for `/metrics`. Open [local alerts](http://127.0.0.1:9090/alerts) to check availability, stalled requests, unexpected labels and rejected traffic.

Keep both services on localhost. For remote clients, use a trusted HTTPS gateway. See [operations and rollback](DEPLOYMENT.md#operations-and-rollback).

Stop the local stack with `docker compose -p bhasharoute-check down`.

</details>

## Evaluation results

**V2 routed 50 of 54 fresh complaints correctly**, up from 46 for v1. These results compare the Qwen adapters, each with its own prompt. The CPU demo is a separate classifier.

| Metric | v1 | v2 |
|---|---:|---:|
| Fresh test accuracy | 85.19% (46/54) | **92.59% (50/54)** |
| Overall accuracy across 240 cases | 81.25% (195/240) | **93.75% (225/240)** |
| Unauthorized transaction detection (recall) | 60% (24/40) | **97.5% (39/40)** |

V2 caught 39 of 40 reports of unauthorized payments. It also flagged 10 of the other 200 complaints, up from 5 for v1. **A person should check every alert.** The model cannot confirm fraud or move money.

All cases were synthetic. We reserved 54 for the final test and used the other 186 during development or model selection. The labels were not independently verified.

## Training and evaluation tools

[Adapter weights](v2/adapter_model.safetensors) · [System prompt](v2/prompt.txt) · [Targeted examples](v2/targeted.jsonl) · [Training details](MODEL_CARD.md#training)

<details>
<summary><strong>Repeat the v2 training run</strong></summary>

Adaption AutoScientist trained v1 on 1,116 fictional complaints. For v2, we added 144 examples focused on common routing mistakes and reused 72 examples from the original seed set. We ran v2 training and evaluation on free Kaggle compute.

On a CUDA host, install PyTorch, Transformers 5.20.2, Accelerate, Hugging Face Hub and safetensors. Then run

```sh
python train_v2.py Ankitkumar1141/adaption_payment_issue_classifier
```

The script downloads the pinned v1 adapter and base model. It writes the new adapter to `private/retrained-v2`, which must not already exist.

</details>

<details>
<summary><strong>Rebuild the CPU classifiers and compare predictions</strong></summary>

Run in a fresh checkout with Python 3.13. These commands regenerate local datasets and weights.

```sh
python -m pip install -r requirements.txt
python train.py
python flat.py
python expand.py
python train.py
python audit.py train.jsonl
python challenge.py
python probe.py --expanded
python evaluate.py
```

Use `python route.py` for the seed classifier or `python route.py --expanded` for the expanded classifier.

The [60 comparison prompts](evaluation_inputs.jsonl) cover 24 development and 36 stress cases. Keep them out of training. To compare two checkpoints, save one JSON object per line for each, such as `{"id":0,"prediction":"recipient_missing"}`, then run

```sh
python evaluate.py --base private/base.jsonl --candidate private/candidate.jsonl
```

This smaller comparison is separate from the 240-case evaluation above. The scorer rejects missing or duplicate IDs and counts extra prose as an error.

</details>
