import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from local_ai_doctor import atlas, checks, cli, probes
from tests.windows_fixture import simulated_windows


class AtlasLookupTests(unittest.TestCase):
    def test_specific_signatures_and_platform_filter(self):
        self.assertEqual(atlas.lookup("RuntimeError: CUDA out of memory. Tried to allocate 12 MiB")[0]["id"],
                         "pytorch-cuda-out-of-memory")
        self.assertFalse(atlas.lookup("CUDA out of memory", "cuda"))
        self.assertEqual(atlas.lookup("CUDAERRORINSUFFICIENTDRIVER", "cuda")[0]["id"],
                         "cuda-insufficient-driver")
        self.assertEqual(atlas.lookup("OLLAMA: model 'private/model:latest' not found")[0]["id"],
                         "ollama-missing-model")

    def test_generic_status_and_connection_errors_need_ollama_context(self):
        for excerpt in ("connection refused", "400 Bad Request", "500 Internal Server Error", "503 Service Unavailable"):
            with self.subTest(excerpt=excerpt):
                self.assertFalse(atlas.lookup(excerpt))
                self.assertEqual(atlas.lookup(excerpt, "ollama")[0]["platform"], "ollama")
        self.assertFalse(atlas.lookup("OpenAI request failed: 500 Internal Server Error"))
        self.assertFalse(atlas.lookup("1500 Internal Server Error", "ollama"))

    def test_results_are_bounded_deterministic_and_never_echo_input(self):
        excerpt = ("private-token cudaErrorNoDevice cudaErrorMemoryAllocation cudaErrorInitializationError "
                   "cudaErrorInsufficientDriver cudaErrorNoKernelImageForDevice")
        first = atlas.lookup(excerpt)
        self.assertEqual(first, atlas.lookup(excerpt))
        self.assertEqual(len(first), atlas.MATCH_LIMIT)
        self.assertNotIn("private-token", json.dumps(first))
        self.assertEqual(len(atlas.ENTRIES), len(atlas.BY_ID))
        for result in first:
            self.assertEqual(result["url"], atlas.ATLAS_URL + "#" + result["id"])
            self.assertTrue(result["next_check"])

    def test_invalid_or_unsupported_queries_fail_without_data_in_the_error(self):
        for excerpt, platform in [(" ", None), ("private-token" * 100, None), (42, None), ("valid", "private-token")]:
            with self.subTest(platform=platform):
                with self.assertRaisesRegex(ValueError, "^Provide a non-empty error excerpt") as error:
                    atlas.lookup(excerpt, platform)
                self.assertNotIn("private-token", str(error.exception))


class ReportIntegration(unittest.TestCase):
    def test_findings_link_only_when_evidence_matches(self):
        for state, expected in (("refused", ["ollama-connection-refused"]), ("timeout", []),
                                ("http_error", [])):
            with self.subTest(state=state), patch.object(probes, "request", return_value=probes.Response(state)):
                findings = checks.ollama_checks(probes.local_endpoint(None), True, "Windows")
                report = checks.Diagnosis("Windows", "x86-64", findings)
                self.assertEqual([row["id"] for row in atlas.related(report)], expected)

    def test_cpu_only_and_mac_no_cuda_separated(self):
        cpu_torch = probes.Torch("ok")
        self.assertEqual(checks.torch_check(cpu_torch, "Linux").atlas_id, "pytorch-cpu-only-build")
        self.assertIsNone(checks.torch_check(cpu_torch, "Darwin").atlas_id)
        self.assertIsNone(checks.torch_check(probes.Torch("isolated_missing"), "Windows").atlas_id)

    def test_default_json_keeps_v1_shape(self):
        base = json.loads(cli.json_report(simulated_windows()))
        self.assertEqual(set(base), {"schema_version", "doctor_version", "system", "architecture", "checks"})
        self.assertEqual(base["schema_version"], 1)
        self.assertEqual(set(base["checks"][0]), {"key", "name", "status", "evidence", "docs", "cause", "fix"})
        enriched = cli.report_data(simulated_windows(), include_atlas=True)
        self.assertIn("atlas", enriched)
        self.assertEqual(enriched["checks"], cli.report_data(simulated_windows())["checks"])
        self.assertNotIn("fixture/private-model", json.dumps(enriched))

    def test_cli_atlas_flag_adds_links_to_terminal_json_and_markdown(self):
        with patch.object(probes, "request", return_value=probes.Response("refused")):
            findings = checks.ollama_checks(probes.local_endpoint(None), True, "Windows")
        result = checks.Diagnosis("Windows", "x86-64", findings)
        url = atlas.ATLAS_URL + "#ollama-connection-refused"
        with tempfile.TemporaryDirectory() as directory, patch.object(cli, "diagnose", return_value=result):
            output, stderr = io.StringIO(), io.StringIO()
            report = Path(directory) / "report.md"
            with redirect_stdout(output), redirect_stderr(stderr):
                self.assertEqual(cli.main(["--atlas", "--report", str(report)]), 0)
            self.assertIn(url, output.getvalue())
            self.assertIn(url, report.read_text(encoding="utf-8"))
            with redirect_stdout(output := io.StringIO()):
                self.assertEqual(cli.main(["--format", "json", "--atlas"]), 0)
            self.assertEqual(json.loads(output.getvalue())["atlas"][0]["url"], url)
