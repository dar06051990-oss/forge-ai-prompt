"""Run from extension root: python -m unittest discover -s tests -p test_fap_llm_api.py"""
import base64
import io
import json
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import fap_llm_api as api


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send_json(self, body, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        try:
            self.wfile.write(json.dumps(body, ensure_ascii=False).encode("utf-8"))
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        self.server.calls.append(("GET", self.path, self.headers.get("Authorization"), None))
        if self.path == "/api/inference/loaded-models":
            return self.send_json({"data": [{"id": "resident-qwen", "loaded": True}]})
        if self.path != "/v1/models":
            return self.send_json({"error": "wrong endpoint"}, 404)
        if self.server.slow_catalog:
            time.sleep(.25)
        if self.server.empty_catalog:
            return self.send_json({"data": []})
        if self.server.fail:
            return self.send_json({"error": {"message": "invalid key demo-secret"}}, 401)
        self.send_json({"data": [{"id": "qwen-vl"}, {"id": "text-model", "alias_for": "real-repo"}, {"id": "qwen-vl"},
                                {"id": "diffusion", "task": "text-to-image"}, {}, {"id": ""}]})

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append(("POST", self.path, self.headers.get("Authorization"), data))
        if self.path == "/api/inference/unload":
            return self.send_json(self.server.unload_answer, self.server.unload_status)
        self.send_json(self.server.answer)


class APITest(unittest.TestCase):
    def setUp(self):
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.calls = []
        self.http.fail = False
        self.http.slow_catalog = False
        self.http.empty_catalog = False
        self.http.unload_answer = {"status": "unloaded"}
        self.http.unload_status = 200
        self.http.answer = {"choices": [{"message": {"content": "Готовый промт", "reasoning_content": "not output"}}]}
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.http.server_port}"

    def tearDown(self):
        self.http.shutdown()
        self.http.server_close()
        self.thread.join()

    def generate(self, provider="LM Studio", image=None, thinking=False):
        return api.generate(api.connection(provider, self.url, "demo-secret"), "qwen-vl",
                            "рыжий кот", "Write a prompt", image, 512, .7, 64, .95, thinking)

    def test_defaults(self):
        self.assertEqual(api.connection("LM Studio").base_url, "http://127.0.0.1:1234/v1")
        self.assertEqual(api.connection("Unsloth").base_url, "http://127.0.0.1:8888/v1")
        self.assertEqual(api.connection("Other", self.url + "/v1/").base_url, self.url + "/v1")
        for bad in ["file:///tmp/x", "http://secret:pass@localhost", "http://localhost?q=1"]:
            with self.assertRaises(ValueError):
                api.connection("Other", bad)

    def test_models_filter_and_auth(self):
        self.assertEqual(api.list_models(api.connection("Unsloth", self.url, "demo-secret")),
                         ["qwen-vl", "text-model"])
        self.assertEqual(self.http.calls[-1][:3], ("GET", "/v1/models", "Bearer demo-secret"))

    def test_text_unicode_and_options(self):
        self.assertEqual(self.generate(), "Готовый промт")
        verb, path, _, body = self.http.calls[-1]
        self.assertEqual((verb, path), ("POST", "/v1/chat/completions"))
        self.assertEqual(body["messages"], [{"role": "system", "content": "Write a prompt"},
                                            {"role": "user", "content": "рыжий кот"}])
        self.assertEqual(body["max_tokens"], 512)
        self.assertEqual(body["top_k"], 64)
        self.assertNotIn("reasoning_effort", body)
        self.generate(thinking=True)
        self.assertEqual(self.http.calls[-1][3]["reasoning_effort"], "medium")
        self.generate("Other")
        self.assertNotIn("top_k", self.http.calls[-1][3])

    def test_vision_unsloth(self):
        from PIL import Image
        self.generate("Unsloth", Image.new("RGB", (320, 192), "green"), True)
        body = self.http.calls[-1][3]
        self.assertTrue(body["enable_thinking"])
        self.assertFalse(body["enable_tools"])
        content = body["messages"][-1]["content"]
        url = content[1]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/jpeg;base64,"))
        with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
            self.assertEqual(image.size, (320, 192))
        self.generate("Unsloth", thinking=False)
        self.assertFalse(self.http.calls[-1][3]["enable_thinking"])

    def test_error_redacts_secret(self):
        self.http.fail = True
        with self.assertRaisesRegex(RuntimeError, r"401.*\[redacted\]") as err:
            api.list_models(api.connection("Unsloth", self.url, "demo-secret"))
        self.assertNotIn("demo-secret", str(err.exception))

    def test_unsloth_slow_catalog_falls_back_to_loaded(self):
        self.http.slow_catalog = True
        result, source = api.discover_models(api.connection("Unsloth", self.url, "demo-secret"), full_timeout=.05)
        self.assertEqual((result, source), (["resident-qwen"], "loaded"))
        self.assertEqual([x[1] for x in self.http.calls], ["/v1/models", "/api/inference/loaded-models"])
        self.assertTrue(all(x[2] == "Bearer demo-secret" for x in self.http.calls))

    def test_empty_catalog_falls_back_only_for_unsloth(self):
        self.http.empty_catalog = True
        self.assertEqual(api.discover_models(api.connection("Unsloth", self.url)),
                         (["resident-qwen"], "loaded"))
        self.assertEqual(api.discover_models(api.connection("LM Studio", self.url)),
                         ([], "catalog"))

    def test_auth_failure_does_not_try_other_endpoint(self):
        self.http.fail = True
        with self.assertRaisesRegex(RuntimeError, "401"):
            api.discover_models(api.connection("Unsloth", self.url, "demo-secret"))
        self.assertEqual([x[1] for x in self.http.calls], ["/v1/models"])

    def test_unload_only_selected_model_without_cancelling_chats(self):
        conn = api.connection("Unsloth", self.url, "demo-secret")
        api.list_models(conn)
        self.assertEqual(api.unload_model(conn, "text-model"), "real-repo")
        self.assertEqual(self.http.calls[-1], ("POST", "/api/inference/unload", "Bearer demo-secret",
                                             {"model_path": "real-repo", "force_cancel_active": False}))
        with self.assertRaises(ValueError):
            api.unload_model(api.connection("LM Studio", self.url), "text-model")

    def test_unload_rejection_and_missing_confirmation(self):
        conn = api.connection("Unsloth", self.url, "demo-secret")
        self.http.unload_status = 403
        self.http.unload_answer = {"detail": "Inference only"}
        with self.assertRaisesRegex(RuntimeError, "403"):
            api.unload_model(conn, "qwen-vl")
        self.http.unload_status = 200
        self.http.unload_answer = {"status": "busy"}
        with self.assertRaisesRegex(RuntimeError, "did not confirm"):
            api.unload_model(conn, "qwen-vl")

    def test_final_text_only(self):
        self.http.answer = {"choices": [{"message": {"content": "<think>thinking</think> final"}}]}
        self.assertEqual(self.generate(), "final")
        self.http.answer = {"choices": [{"message": {"reasoning_content": "thinking"}}]}
        with self.assertRaisesRegex(RuntimeError, "no final text"):
            self.generate()


if __name__ == "__main__":
    unittest.main()
