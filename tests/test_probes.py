import errno
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path, PureWindowsPath
from unittest.mock import patch

from local_ai_doctor import probes as p


class EndpointTests(unittest.TestCase):
    def test_accepts_only_explicit_local_endpoints(self):
        for value, address, port in (
            (None, "127.0.0.1", 11434), ("localhost:2003", "localhost", 2003),
            ("0.0.0.0:8090", "127.0.0.1", 8090), ("[::]:8091", "::1", 8091),
            ("::1", "::1", 11434), ("http://127.0.0.2:8080/", "127.0.0.2", 8080),
            ("http://[::1]:9000", "::1", 9000),
        ):
            with self.subTest(value=value):
                self.assertEqual(p.local_endpoint(value), p.Endpoint("ok", address, port))

    def test_rejects_unsafe_or_bad_endpoints(self):
        for value, state in (
            ("machine.internal:11434", "remote"), ("192.168.2.9:11434", "remote"),
            ("https://localhost:11434", "unsupported"), ("127.0.0.1:0", "invalid"),
            ("127.0.0.1:", "invalid"), ("127.0.0.1:99999", "invalid"),
            ("http://user:secret@localhost:1", "invalid"), ("http://localhost/api/ps", "invalid"),
            ("http://localhost/?key=secret", "invalid"), ("http://localhost/#secret", "invalid"),
            ("http://localhost/?", "invalid"), ("http://[::1]extra:8802", "invalid"),
            ("http://[bad]:8080", "invalid"), ("http://localhost:abc", "invalid"),
            ("http://localhost\\remote", "invalid"), ("ftp://localhost", "invalid"),
        ):
            with self.subTest(value=value):
                self.assertEqual(p.local_endpoint(value).state, state)

    def test_http_boundary_rejects_untrusted_targets_and_non_read_routes(self):
        with patch.object(p.http.client, "HTTPConnection") as connection:
            for host, port, route in (
                ("example.invalid", 11434, "/api/version"), ("localhost", 11434, "/api/version"),
                ("192.168.1.1", 11434, "/api/version"), ("127.0.0.1", 0, "/api/version"),
                ("127.0.0.1", 11434, "/api/pull"), ("127.0.0.1", 11434, "/api/version?secret=1"),
            ):
                self.assertEqual(p.request(host, port, route), p.Response("invalid"))
            connection.assert_not_called()

    def test_response_deadline_interrupts_a_stalled_local_body(self):
        release_handler = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", "100")
                self.end_headers()
                release_handler.wait(4)

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = threading.Thread(target=server.handle_request, daemon=True)
            worker.start()
            try:
                with patch.object(p, "HTTP_RESPONSE_TIMEOUT", 0.2):
                    result = p.request("127.0.0.1", server.server_port, "/api/version")
                self.assertEqual(result, p.Response("timeout", connected=True))
            finally:
                release_handler.set()
                worker.join(5)

    def test_distinguishes_refusal_and_timeout(self):
        with patch.object(p.http.client, "HTTPConnection") as constructor:
            connection = constructor.return_value
            connection.connect.side_effect = ConnectionRefusedError(errno.ECONNREFUSED, "private")
            self.assertEqual(p.request("127.0.0.1", 11434, "/api/version"), p.Response("refused"))
            connection.connect.side_effect = TimeoutError
            self.assertEqual(p.request("127.0.0.1", 11434, "/api/version"), p.Response("timeout"))
            connection.close.assert_called()


class SystemProbes(unittest.TestCase):
    def test_linux_memory_total_and_available(self):
        sample = "MemTotal:  8192 kB\nMemFree: 512 kB\nMemAvailable:  4096 kB\n"
        self.assertEqual(p.linux_memory(sample), p.Memory(8 * p.MIB, 4 * p.MIB))
        self.assertEqual(p.linux_memory("MemTotal: 8192 kB\n"), p.Memory(8 * p.MIB, None))
        self.assertIsNone(p.linux_memory("malformed"))

    def test_windows_memory_layout(self):
        # Win32 MEMORYSTATUSEX is 64 bytes on Windows.
        self.assertEqual(p.ctypes.sizeof(p.WindowsMemory), 64)

    def test_windows_memory_kernel_call(self):
        def mock_call(pointer):
            memory = p.ctypes.cast(pointer, p.ctypes.POINTER(p.WindowsMemory)).contents
            self.assertEqual(memory.length, p.ctypes.sizeof(p.WindowsMemory))
            memory.total, memory.available = 32 * p.GIB, 12 * p.GIB
            return 1

        with patch.object(p.ctypes, "windll", create=True) as library:
            library.kernel32.GlobalMemoryStatusEx.side_effect = mock_call
            self.assertEqual(p.read_memory("Windows"), p.Memory(32 * p.GIB, 12 * p.GIB))

    def test_windows_gpu_names_sanitised_to_vendor(self):
        self.assertEqual(p.windows_adapters('["Intel Iris Xe", "Private NVIDIA GPU"]'), ("Intel", "NVIDIA"))
        self.assertEqual(p.windows_adapters('"AMD Radeon"'), ("AMD",))
        self.assertIsNone(p.windows_adapters("[42]"))

    def test_macos_gpu_data(self):
        data = '{"SPDisplaysDataType":[{"sppci_model":"Apple M2"},{"sppci_model":"AMD Radeon"}]}'
        self.assertEqual(p.mac_adapters(data), ("Apple", "AMD"))
        self.assertIsNone(p.mac_adapters("bad JSON"))

    def test_disk_uses_nearest_existing_model_parent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertGreaterEqual(p.disk_free(root / "missing" / "models", "Linux", True), 0)
            self.assertIsNone(p.disk_free(root / "missing", "Linux"))

    def test_windows_explicit_unc_path_is_not_accessed(self):
        with patch.object(p.shutil, "disk_usage") as disk:
            self.assertIsNone(p.disk_free(PureWindowsPath(r"\\private-server\share"), "Windows", True))
            disk.assert_not_called()

    def test_relative_path_entries_are_ignored(self):
        with patch.object(p.os, "get_exec_path", return_value=["", ".", "relative"]):
            with patch.object(p.shutil, "which") as which:
                self.assertIsNone(p.find_program("some-missing-executable", "Linux"))
                which.assert_not_called()

    def test_subprocess_reports_timeout_and_unavailable(self):
        with patch.object(p.subprocess, "run", side_effect=subprocess.TimeoutExpired(["program"], 1)):
            self.assertEqual(p.run(["program"]).state, "timeout")
        with patch.object(p.subprocess, "run", side_effect=FileNotFoundError):
            self.assertEqual(p.run(["program"]).state, "unavailable")

    def test_subprocess_runs_current_python(self):
        result = p.run([sys.executable, "-B", "-c", "print('ok')"])
        self.assertEqual(result.state, "ok")
        self.assertEqual(result.stdout.strip(), "ok")


class GPUProbeTests(unittest.TestCase):
    def test_nvidia_xml_with_hardware_and_missing_memory(self):
        xml = """<?xml version="1.0"?>
        <!DOCTYPE nvidia_smi_log SYSTEM "nvsmi_device_v12.dtd">
        <nvidia_smi_log><driver_version>576.52</driver_version><cuda_version>12.9</cuda_version>
        <gpu id="private-gpu-id"><product_name>Private name</product_name>
          <fb_memory_usage><total>12288 MiB</total><free>8192 MiB</free></fb_memory_usage></gpu>
        <gpu><fb_memory_usage><total>N/A</total><free>N/A</free></fb_memory_usage></gpu>
        </nvidia_smi_log>"""
        self.assertEqual(p.nvidia_xml(xml), p.Nvidia("ok", "576.52", "12.9", ((12288, 8192), (None, None))))

    def test_nvidia_rejects_unexpected_xml(self):
        self.assertEqual(p.nvidia_xml("<message>no gpu</message>").state, "invalid")
        self.assertEqual(p.nvidia_xml('<!DOCTYPE nvidia_smi_log [<!ENTITY x "hide">]><nvidia_smi_log/>').state,
                         "invalid")

    def test_torch_parser_discards_local_wheel_suffix_and_raw_logs(self):
        output = ('warning that contains a private path\n' + p.TORCH_MARKER +
                  '{"state":"ok", "version":"2.7.0+private", "cuda_build":"12.8", '
                  '"cuda":true,"mps":false,"device_count":1}')
        self.assertEqual(p.torch_result(output), p.Torch("ok", "2.7.0", "12.8", None, True, 1))
        self.assertEqual(p.torch_result(output + "\n" + output).state, "invalid")
        self.assertEqual(p.torch_result(p.TORCH_MARKER + '{"state":"missing"}').state, "missing")

    def test_torch_subprocess_reads_the_selected_python_environment(self):
        fake_torch = """
from types import SimpleNamespace
__version__ = "2.7.0+fixture"
version = SimpleNamespace(cuda="12.8", hip=None)
cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 2)
backends = SimpleNamespace(mps=None)
"""
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "torch.py").write_text(fake_torch, encoding="utf-8")
            with patch.dict(os.environ, PYTHONPATH=directory):
                torch = p.read_torch(False)
        self.assertEqual(torch, p.Torch("ok", "2.7.0", "12.8", None, True, 2))

    def test_mcp_uses_the_system_nvidia_tool_instead_of_path(self):
        with (patch.object(p, "system_nvidia_smi", return_value="/usr/bin/nvidia-smi") as system_tool,
              patch.object(p, "find_program") as path_tool,
              patch.object(p, "run", return_value=p.Command("timeout")) as run):
            self.assertEqual(p.read_nvidia("Linux", restricted=True).state, "timeout")
            system_tool.assert_called_once_with("Linux")
            path_tool.assert_not_called()
            run.assert_called_once_with(["/usr/bin/nvidia-smi", "-q", "-x"], timeout=8)

    def test_isolated_torch_probe_uses_sanitised_python_import_path(self):
        missing = p.Command("ok", p.TORCH_MARKER + '{"state":"missing"}')
        with patch.object(p, "run", return_value=missing) as run:
            self.assertEqual(p.read_torch(False, isolated=True).state, "isolated_missing")
            self.assertEqual(run.call_args.args[0][:4], [sys.executable, "-B", "-I", "-c"])

    def test_torch_skip_does_not_spawn(self):
        with patch.object(p, "run") as run:
            self.assertEqual(p.read_torch(True), p.Torch("skipped"))
            run.assert_not_called()
