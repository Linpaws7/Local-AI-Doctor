import io
import json
import os
import sys
import tempfile
import threading
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

from local_ai_doctor import __version__, cli, probes
from local_ai_doctor.checks import diagnose
from tests.windows_fixture import simulated_windows


class FakeOllama(BaseHTTPRequestHandler):
    calls = []
    mode = "ollama"

    def do_GET(self):
        self.calls.append(self.path)
        if self.mode == "redirect":
            self.send_response(302)
            self.send_header("Location", "http://should-never-be-contacted.invalid/path")
            self.end_headers()
            return
        if self.mode == "conflict":
            self.send_error(404)
            return
        responses = {
            "/api/version": {"version": "0.9.6+private.Release"},
            "/api/tags": {"models": [{"name": "private-organisation/model:latest", "digest": "private-digest"}]},
            "/api/ps": {"models": [{"name": "private-organisation/model:latest", "size": 100, "size_vram": 40}]},
        }
        if self.mode == "partial":
            responses.pop("/api/tags")
        if self.path not in responses:
            self.send_error(404)
            return
        body = json.dumps(responses[self.path]).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        FakeOllama.calls = []
        FakeOllama.mode = "ollama"
        self.server = HTTPServer(("127.0.0.1", 0), FakeOllama)
        thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(self.server.shutdown)
        env = patch.dict(os.environ, {
            "OLLAMA_HOST": f"127.0.0.1:{self.server.server_port}",
            "HTTP_PROXY": "http://hidden-proxy.invalid:80",
            "ALL_PROXY": "http://hidden-proxy.invalid:80",
            "CUDA_PATH": r"C:\Users\Private\CUDA",
            "UNRELATED_API_KEY": "private-api-token",
        })
        env.start()
        self.addCleanup(env.stop)

    def run_cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli.main(["--skip-torch", *args])
        return code, stdout.getvalue(), stderr.getvalue()

    def test_local_http_model_search_report_and_json(self):
        with tempfile.TemporaryDirectory(prefix="private-report-directory-") as directory:
            report = Path(directory) / "doctor.md"
            code, stdout, stderr = self.run_cli(
                "--strict", "--model", "private-organisation/model", "--format", "json", "--report", str(report))
            self.assertEqual((code, stderr), (0, ""))
            self.assertEqual(FakeOllama.calls, ["/api/version", "/api/tags", "/api/ps"])
            found = {row["key"]: row for row in json.loads(stdout)["checks"]}
            self.assertEqual(found["ollama_api"]["status"], "PASS")
            self.assertEqual(found["ollama_expected_model"]["status"], "PASS")
            self.assertIn("60% CPU / 40% GPU", found["ollama_placement"]["evidence"])
            markdown = report.read_text(encoding="utf-8")
            self.assertIn("Official documentation", markdown)
            for secret in ("private-organisation", "private-digest", "private.Release",
                           "private-api-token", "hidden-proxy", "127.0.0.1", "private-report-directory", "Users"):
                self.assertNotIn(secret, stdout + markdown)
            self.assertEqual(self.run_cli("--report", str(report))[0], 2)
            self.assertEqual(report.read_text(encoding="utf-8"), markdown)

    def test_unrelated_listener_is_reported_as_a_possible_port_conflict(self):
        FakeOllama.mode = "conflict"
        code, output, _ = self.run_cli("--strict")
        self.assertEqual(code, 1)
        self.assertIn("A listener occupies port", output)
        self.assertIn("HTTP 404", output)
        self.assertEqual(FakeOllama.calls, ["/api/version"])

    def test_redirect_never_followed(self):
        FakeOllama.mode = "redirect"
        code, output, _ = self.run_cli()
        self.assertEqual(code, 0)
        self.assertIn("HTTP 302", output)
        self.assertNotIn("should-never-be-contacted", output)
        self.assertEqual(FakeOllama.calls, ["/api/version"])

    def test_partial_api_retains_observed_placement(self):
        FakeOllama.mode = "partial"
        code, output, _ = self.run_cli("--strict", "--model", "private-organisation/model", "--format", "json")
        self.assertEqual(code, 0)
        found = {row["key"]: row["status"] for row in json.loads(output)["checks"]}
        self.assertEqual(found["ollama_api"], "WARNING")
        self.assertEqual(found["ollama_models"], "UNKNOWN")
        self.assertEqual(found["ollama_placement"], "PASS")
        self.assertEqual(found["ollama_expected_model"], "UNKNOWN")

    def test_missing_model_triggers_strict_mode(self):
        code, output, _ = self.run_cli("--strict", "--model", "secret/does-not-exist")
        self.assertEqual(code, 1)
        self.assertIn("The requested model is missing", output)
        self.assertNotIn("does-not-exist", output)


class OutputTests(unittest.TestCase):
    def test_all_formats_sanitise_simulated_windows_data(self):
        result = simulated_windows()
        outputs = (cli.markdown_report(result), cli.text_report(result, True), cli.json_report(result))
        for output in outputs:
            for secret in ("DemoPrivate", "fixture/private-model", "fixture-private-key", "fixture-ollama",
                           "127.0.0.1", "PRIVATE_TOKEN"):
                self.assertNotIn(secret, output)
        self.assertIn("GPU visibility", outputs[0])
        self.assertIn("Windows / x86-64", outputs[1])

    def test_verbose_outputs_unknown_guidance(self):
        result = simulated_windows()
        self.assertNotIn("version comparison shows no ceiling mismatch", cli.text_report(result))
        self.assertIn("version comparison shows no ceiling mismatch", cli.text_report(result, True))

    def test_package_version_matches_cli(self):
        project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(project["project"]["version"], __version__)

    @unittest.skipUnless(sys.platform == "win32", "requires a native Windows runner")
    def test_native_windows_memory_api(self):
        result = probes.read_memory("Windows")
        self.assertIsNotNone(result)
        self.assertGreater(result.total, 0)
        self.assertIsNotNone(result.available)

    def test_native_platform_diagnosis(self):
        with patch.dict(os.environ, {"OLLAMA_HOST": "example.invalid"}):
            result = diagnose(skip_torch=True)
        self.assertGreaterEqual(len(result.checks), 15)
        self.assertIn(result.system, {"Windows", "Linux", "macOS", "Other"})
