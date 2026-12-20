import os
import secrets
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import create_app
from inference import artifacts, load_model


class RoutingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        config = {"BACKEND": "baseline", "REQUESTS_PER_MINUTE": "60"}
        for key in ["routing", "metrics"]:
            value = secrets.token_hex(32)
            path = Path(folder.name) / key
            path.write_text(value)
            config[key.upper() + "_TOKEN_FILE"] = str(path)
            setattr(self, key, {"Authorization": "Bearer " + value})
        env = patch.dict(os.environ, config)
        env.start()
        self.addCleanup(env.stop)

    def test_bad_secret_fails_closed(self):
        os.environ["METRICS_TOKEN_FILE"] = os.environ["ROUTING_TOKEN_FILE"]
        with self.assertRaises(RuntimeError), TestClient(create_app()):
            pass

    def test_no_fallback(self):
        with self.assertRaises(RuntimeError):
            load_model("typo")
        with self.assertRaises(RuntimeError), TestClient(create_app(lambda _: lambda text: "oops")):
            pass

    def test_release(self):
        path, prompt = artifacts()
        self.assertGreater(path.stat().st_size, 20000000)
        self.assertIn("unauthorized", prompt)

    def test_auth_and_metrics(self):
        message = "same bill ka paisa do baar kata"
        with TestClient(create_app()) as c:
            self.assertEqual(c.get("/livez").status_code, 200)
            self.assertEqual(c.get("/readyz").status_code, 200)
            for headers in ({}, self.metrics, {"Authorization": "Bearer bad"}):
                self.assertEqual(c.post("/v1/classify", headers=headers).status_code, 401)
            self.assertEqual(c.get("/metrics", headers=self.routing).status_code, 401)
            r = c.post("/v1/classify", json={"message": message}, headers=self.routing)
            self.assertEqual(r.json(), dict(label="duplicate", model="baseline", human_review_required=True))
            self.assertEqual(r.headers["cache-control"], "no-store")
            metrics = c.get("/metrics", headers=self.metrics)
            self.assertIn('routing_requests_total{status="401"} 3.0', metrics.text)
            self.assertIn('routing_decisions_total{queue="duplicate"} 1.0', metrics.text)
            self.assertNotIn(message, metrics.text)
            self.assertNotIn(self.routing["Authorization"], metrics.text)

    def test_body(self):
        with TestClient(create_app()) as c:
            headers = {**self.routing, "Content-Type": "application/json"}
            for body in [b'{', b'{"message":" "}', b'{"message":1}', b'{"message":"x","name":"secret"}',
                         b'{"message":"x","message":"y"}', b'{"message":"\xff"}',
                         b'{"message":"' + b'a'*513 + b'"}', b'[]']:
                r = c.post("/v1/classify", content=body, headers=headers)
                self.assertEqual(r.status_code, 422)
                self.assertNotIn("secret", r.text)
            self.assertEqual(c.post("/v1/classify", content=b"x"*8193, headers=headers).status_code, 413)
            self.assertEqual(c.post("/v1/classify", content=b"{}", headers=self.routing).status_code, 415)
            self.assertEqual(c.post("/v1/classify?a=b", headers=headers).status_code, 400)
            for msg in ("पैसे वापस नहीं आए", "mera refund kab aayega"):
                self.assertEqual(c.post("/v1/classify", json={"message": msg}, headers=headers).status_code, 200)

    def test_limit(self):
        os.environ["REQUESTS_PER_MINUTE"] = "1"
        with TestClient(create_app()) as c:
            for status in (200, 429):
                r = c.post("/v1/classify", json={"message":"login"}, headers=self.routing)
                self.assertEqual(r.status_code, status)
            self.assertIn("retry-after", r.headers)

    def test_invalid_and_failure(self):
        def classify(text):
            if text == "fail":
                raise ValueError("secret")
            return "bad output" if text == "invalid" else "access"

        with TestClient(create_app(lambda _: classify)) as c:
            r = c.post("/v1/classify", json={"message":"invalid"}, headers=self.routing)
            self.assertEqual(r.json()["label"], "review")
            r = c.post("/v1/classify", json={"message":"fail"}, headers=self.routing)
            self.assertEqual(r.status_code, 503)
            self.assertNotIn("secret", r.text)
            self.assertEqual(c.get("/readyz").status_code, 503)
            self.assertEqual(c.get("/livez").status_code, 200)
            self.assertIn("routing_ready 0.0", c.get("/metrics", headers=self.metrics).text)

    def test_concurrent_work(self):
        started, finish = threading.Event(), threading.Event()

        def classify(text):
            if text == "wait":
                started.set()
                finish.wait(5)
            return "review"

        with TestClient(create_app(lambda _: classify)) as c, ThreadPoolExecutor(1) as pool:
            first = pool.submit(c.post, "/v1/classify", json={"message":"wait"}, headers=self.routing)
            try:
                self.assertTrue(started.wait(3))
                r = c.post("/v1/classify", json={"message":"login"}, headers=self.routing)
                self.assertEqual(r.status_code, 503)
                self.assertEqual(r.json()["error"], "busy")
                self.assertEqual(c.get("/readyz").status_code, 200)
            finally:
                finish.set()
            self.assertEqual(first.result().status_code, 200)
