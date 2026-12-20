"""Check a local deployment without printing tokens or user input."""
import argparse
import json
import time
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler
from urllib.error import HTTPError

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

opener = build_opener(ProxyHandler({}), NoRedirect())


def request(path, token=None, post=False, expected=200):
    headers = {}
    data = None
    if token:
        headers["Authorization"] = "Bearer " + (Path("private/secrets") / token).read_text().strip()
    if post:
        data = json.dumps({"message": "same bill ka paisa do baar kata"}).encode()
        headers["Content-Type"] = "application/json"
    req = Request("http://127.0.0.1:8000" + path, data=data, headers=headers)
    try:
        response = opener.open(req, timeout=60)
    except HTTPError as exc:
        response = exc
    with response:
        if response.status != expected:
            raise RuntimeError(f"{path} returned {response.status}")
        return response.read()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["baseline", "v2"])
    parser.add_argument("--monitoring", action="store_true")
    args = parser.parse_args()
    request("/livez")
    request("/readyz")
    request("/v1/classify", post=True, expected=401)
    request("/metrics", "routing", expected=401)
    result = json.loads(request("/v1/classify", "routing", True))
    if result != dict(label="duplicate", human_review_required=True, model=args.backend):
        raise RuntimeError("Unexpected model, label or review policy")
    if b"routing_ready 1.0" not in request("/metrics", "metrics"):
        raise RuntimeError("Missing readiness metric")
    print("API checks passed for", args.backend)

    if args.monitoring:
        endpoint = "http://127.0.0.1:9090/api/v1/"
        for _ in range(12):
            try:
                with opener.open(endpoint + "query?query=routing_ready", timeout=3) as r:
                    values = json.load(r)["data"]["result"]
                with opener.open(endpoint + "rules", timeout=3) as r:
                    groups = json.load(r)["data"]["groups"]
                rules = [rule for group in groups if group["name"] == "routing" for rule in group["rules"]]
                if (any(v["metric"]["job"] == "bhasharoute" and v["value"][1] == "1" for v in values)
                        and len(rules) == 4 and all(rule["health"] == "ok" for rule in rules)):
                    print("Prometheus scrape and four rules verified")
                    break
            except OSError:
                pass
            time.sleep(4)
        else:
            raise RuntimeError("Prometheus did not observe a ready API with healthy rules")
