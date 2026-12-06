import unittest
from unittest.mock import patch

from local_ai_doctor import checks as c, probes as p
from tests.windows_fixture import simulated_windows


def statuses(diagnosis):
    return {check.key: check.status for check in diagnosis}


class RuleTests(unittest.TestCase):
    def test_unsupported_python_short_circuits_system_probes(self):
        with patch.object(c.sys, "version_info", (3, 10, 12)), patch.object(p, "read_torch") as read_torch:
            self.assertEqual(statuses(c.diagnose().checks), {"python": "FAIL"})
            read_torch.assert_not_called()

    def test_low_and_unmeasured_ram(self):
        low = c.memory_check("Windows", p.Memory(8 * p.GIB, p.GIB))
        self.assertEqual(low.status, "WARNING")
        mac = c.memory_check("Darwin", p.Memory(16 * p.GIB, None))
        self.assertEqual(mac.status, "UNKNOWN")
        self.assertIn("16.0 GiB", mac.evidence)

    def test_low_disk_space(self):
        with patch.object(p, "disk_free", side_effect=[2 * p.GIB, 20 * p.GIB]):
            working, models = c.storage_checks("Linux", None)
        self.assertEqual((working.status, models.status), ("WARNING", "PASS"))

    def test_nvidia_driver_errors_are_contextual(self):
        self.assertEqual(c.nvidia_checks(p.Nvidia("missing"), ("Intel",))[0].status, "UNKNOWN")
        self.assertEqual(c.nvidia_checks(p.Nvidia("missing"), ("NVIDIA",))[0].status, "WARNING")
        self.assertEqual(c.nvidia_checks(p.Nvidia("error", code=9), None)[0].status, "FAIL")
        self.assertEqual(c.nvidia_checks(p.Nvidia("error", code=4), ("NVIDIA",))[0].status, "FAIL")
        self.assertEqual(c.nvidia_checks(p.Nvidia("timeout"), ("NVIDIA",))[0].status, "WARNING")

    def test_low_nvidia_vram_requires_free_memory_evidence_for_all_devices(self):
        low = p.Nvidia("ok", "550.12", "12.4", ((8192, 256), (4096, 512)))
        self.assertEqual(c.nvidia_checks(low, ("NVIDIA",))[1].status, "WARNING")
        partial = p.Nvidia("ok", "550.12", "12.4", ((8192, 256), (4096, None)))
        self.assertEqual(c.nvidia_checks(partial, ("NVIDIA",))[1].status, "PASS")

    def test_cuda_build_higher_than_driver_only_warns(self):
        nvidia = p.Nvidia("ok", "550.12", "12.4")
        torch = p.Torch("ok", "2.7.0", "12.8")
        self.assertEqual(c.cuda_check(nvidia, torch).status, "WARNING")
        available = p.Torch("ok", "2.7.0", "12.8", cuda=True, devices=1)
        self.assertEqual(c.cuda_check(nvidia, available).status, "PASS")
        self.assertEqual(c.cuda_check(nvidia, p.Torch("ok", "2.7.0", "12.4")).status, "UNKNOWN")

    def test_torch_mps_rocm_cpu_and_import_errors(self):
        self.assertEqual(c.torch_check(p.Torch("ok", mps=True), "Darwin").status, "PASS")
        hip = p.Torch("ok", hip_build="6.2", cuda=True, devices=1)
        self.assertIn("ROCm/HIP", c.torch_check(hip, "Linux").evidence)
        self.assertEqual(c.torch_check(p.Torch("ok"), "Windows").status, "WARNING")
        self.assertEqual(c.torch_check(p.Torch("import_error"), "Windows").status, "FAIL")
        self.assertEqual(c.torch_check(p.Torch("timeout"), "Windows").status, "UNKNOWN")

    def test_gpu_masks_and_environment_values(self):
        result = c.environment_check({"CUDA_VISIBLE_DEVICES": "-1", "CONDA_PREFIX": "private",
                                      "UNRELATED_TOKEN": "secret"})
        self.assertEqual(result.status, "WARNING")
        self.assertNotIn("private", result.evidence)
        self.assertNotIn("UNRELATED_TOKEN", result.evidence)
        self.assertEqual(c.environment_check({"CUDA_VISIBLE_DEVICES": "2"}).status, "PASS")

    def test_simulated_windows_findings(self):
        result = simulated_windows()
        self.assertEqual(result.system, "Windows")
        found = statuses(result.checks)
        expected = {"nvidia": "PASS", "vram": "PASS", "torch": "WARNING", "cuda": "UNKNOWN",
                    "ollama_api": "PASS", "ollama_expected_model": "PASS", "ollama_placement": "WARNING",
                    "env": "WARNING"}
        self.assertEqual({key: found[key] for key in expected}, expected)

    def test_partial_and_inconsistent_placement(self):
        check = c.Check("placement", "placement", "UNKNOWN", "", c.OLLAMA_RUNNING)
        dual = c.running_check(check, [{"size": 1000, "size_vram": 520}, {"size": 100, "size_vram": 100}])
        self.assertEqual(dual.status, "PASS")
        self.assertIn("48% CPU / 52% GPU", dual.evidence)
        self.assertIn("GPU only", dual.evidence)
        tiny = c.running_check(check, [{"size": 99999, "size_vram": 1}])
        self.assertIn("99% CPU / 1% GPU", tiny.evidence)
        self.assertEqual(c.running_check(check, [{"size": 100, "size_vram": 101}]).status, "UNKNOWN")
        self.assertEqual(c.running_check(check, [{"size": 100}]).status, "UNKNOWN")


class OllamaRules(unittest.TestCase):
    def test_untrusted_hosts_never_contacted(self):
        with patch.object(p, "request") as request:
            for host in ("corp.internal", "https://127.0.0.1", "http://bob:password@localhost"):
                result = statuses(c.ollama_checks(p.local_endpoint(host), True, "Windows"))
                self.assertEqual(result["ollama_port"], "UNKNOWN")
            request.assert_not_called()

    def test_timeout_is_not_reported_as_a_confirmed_conflict(self):
        with patch.object(p, "request", return_value=p.Response("timeout", connected=True)):
            result = statuses(c.ollama_checks(p.local_endpoint(None), True, "Windows"))
        self.assertEqual((result["ollama_api"], result["ollama_port"]), ("WARNING", "UNKNOWN"))

    def test_refused_is_distinct_from_an_occupied_port(self):
        with patch.object(p, "request", return_value=p.Response("refused")):
            closed = statuses(c.ollama_checks(p.local_endpoint(None), True, "Windows"))
        with patch.object(p, "request", return_value=p.Response("http_error", status=404, connected=True)):
            conflict = statuses(c.ollama_checks(p.local_endpoint(None), True, "Windows"))
        self.assertEqual((closed["ollama_api"], closed["ollama_port"]), ("FAIL", "PASS"))
        self.assertEqual((conflict["ollama_api"], conflict["ollama_port"]), ("FAIL", "WARNING"))

    def test_installed_model_lookup(self):
        self.assertEqual(c.expected_model_check([{"model": "qwen:latest"}], "qwen").status, "PASS")
        self.assertEqual(c.expected_model_check([{"name": "private/qwen:8b"}], "private/qwen:4b").status, "FAIL")
        self.assertEqual(c.expected_model_check(None, "any").status, "UNKNOWN")
        self.assertEqual(c.expected_model_check([{}], "qwen").status, "UNKNOWN")

    def test_localhost_falls_back_to_ipv6_after_refusal(self):
        with patch.object(p, "request", side_effect=[
            p.Response("refused"),
            p.Response("ok", {"version": "0.9.6"}, connected=True),
            p.Response("ok", {"models": []}, connected=True),
            p.Response("ok", {"models": []}, connected=True),
        ]) as request:
            results = statuses(c.ollama_checks(p.local_endpoint("localhost"), True, "Windows"))
        self.assertEqual([call.args[0] for call in request.call_args_list], ["127.0.0.1", "::1", "::1", "::1"])
        self.assertEqual(results["ollama_api"], "PASS")
        self.assertEqual(results["ollama_models"], "WARNING")
        self.assertEqual(results["ollama_placement"], "UNKNOWN")
