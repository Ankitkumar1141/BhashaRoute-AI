# BhashaRoute service

Use only fictional messages. Each response suggests a queue for human review. No payment action is performed. The API runs one worker for one shared service credential. It does not authenticate individual bank customers. Keep the service and Prometheus on a trusted host.

## CPU integration check

From the project root with Docker Compose installed, run these commands.

~~~sh
python init_tokens.py
docker compose -p bhasharoute-check up -d --build --wait
python smoke_api.py baseline --monitoring
docker compose -p bhasharoute-check exec -T prometheus promtool check config /etc/prometheus/prometheus.yml
~~~

The default Compose stack explicitly builds the **baseline** target for offline CPU integration. It uses the expanded linear classifier. The v2 evaluation numbers do not apply. A response must say which backend served it. The API alone defaults to v2 and never switches to baseline on failure.

The initialization script creates independent random routing and metrics tokens under private/secrets and leaves existing files untouched. Keep these files outside version control. On Linux, file-backed secrets must be readable by container UID 10001 for routing and metrics, and by the Prometheus user for metrics. Grant only the required read ACLs or use platform-managed secrets. For rotation, issue new tokens, update authorized clients and recreate the containers. Restarting a worker resets its in-memory rate limit.

The service checks workflow runs the CPU tests and a live monitoring check on pull requests and pushes to main. To run the unit tests locally, install requirements-api.txt and httpx==0.28.1, then run python -m unittest -v test_api.

## HTTP contract

Send POST /v1/classify to http://127.0.0.1:8000 with an Authorization header containing Bearer followed by the routing token. Use application/json and a single message field. No query parameters, compressed bodies or extra fields. The maximum body is 8192 bytes with a five-second read deadline. The trimmed message must contain 1–512 characters including a letter or number.

~~~python
import json
from pathlib import Path
from urllib.request import Request, urlopen

token = Path("private/secrets/routing").read_text().strip()
request = Request(
    "http://127.0.0.1:8000/v1/classify",
    data=json.dumps({"message": "same bill ka paisa do baar kata"}).encode(),
    headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
)
with urlopen(request, timeout=60) as response:
    print(json.load(response))
~~~

An example CPU response follows.

~~~json
{"label":"duplicate","model":"baseline","human_review_required":true}
~~~

The six possible labels are in the model card. Invalid generated labels map to review. Never retry an authorization or validation error without correcting the request. On 429 or busy 503, respect Retry-After and bound retries. On model_unavailable, route to a person. The service never echoes the complaint. X-Request-ID is generated per response. Keep client, proxy and diagnostics logs free of tokens, request bodies and query strings.

## GPU deployment

Provision a CUDA-capable Linux host with the NVIDIA container runtime and a trusted standalone snapshot of Qwen/Qwen3.5-2B at revision 15852e8c16360a2fea060d615a32b45270f8a8fc. Verify the snapshot against the trusted source before mounting. Include the tokenizer, chat template, config and safetensors. Cache symlinks pointing outside the mounted directory will not resolve. The service verifies the adapter and prompt digests. It does not independently authenticate the base files.

Set QWEN_SNAPSHOT to the absolute directory on the host. Use the following pair of Compose files for all v2 operations. Stop the local test stack with `docker compose -p bhasharoute-check down` before reusing its ports.

~~~sh
python init_tokens.py
docker compose -f compose.yaml -f compose.v2.yaml config --quiet
docker compose -f compose.yaml -f compose.v2.yaml up -d --build --wait --wait-timeout 360
python smoke_api.py v2 --monitoring
~~~

The v2 image requires a GPU for startup. It loads local weights, merges 96 LoRA updates and runs a warmup before accepting traffic. Keep one worker per GPU. One inference can run at a time. The process accepts at most 60 authenticated classification attempts per rolling minute by default. Set REQUESTS_PER_MINUTE to change that budget. Use an upstream gateway for per-client quotas, TLS, timeouts, caller identity and limits before authentication. The API binds only to host loopback through Compose. Do not expose the container port or monitoring UI directly to the internet.

## Operations and rollback

GET /livez checks process responsiveness. GET /readyz checks model availability. Both return status only. GET /metrics requires the separate metrics bearer token. Prometheus on http://127.0.0.1:9090 scrapes every 15 seconds. Inspect Targets for a healthy bhasharoute target and Alerts for the four rules. No outbound notification destination is configured.

Useful PromQL queries include the following.

~~~promql
sum by (status) (rate(routing_requests_total[5m]))
histogram_quantile(0.95, sum by (le) (rate(routing_duration_seconds_bucket[5m])))
sum by (queue) (increase(routing_decisions_total[1h]))
increase(routing_invalid_outputs_total[10m])
~~~

Metrics contain aggregate counts and timings. They cannot measure correctness without independently reviewed labels. Dashboard retention is seven days or 1 GB, whichever limit is reached first.

An inference exception marks the model unavailable until restart. Docker restart policies respond to process exits. A failed health check alone requires operator intervention. Drain requests, verify GPU memory and the snapshot, then recreate the API. For rollback retain the previously approved image digest, matching snapshot and prompt. Restore that release, rerun the smoke test and confirm a successful scrape before reopening traffic. Never substitute the CPU classifier for a failed v2 deployment.

Before live use, validate the actual GPU build with synthetic smoke and regression tests, perform load tests, configure a trusted TLS gateway and alert destination, and approve data handling and human review. Use `docker compose -p bhasharoute-check down` to stop the test stack. Keep the volume if monitoring history is needed.
