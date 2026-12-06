import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import asynccontextmanager
from datetime import timedelta
from http.server import HTTPServer
from pathlib import Path

from local_ai_doctor import __version__, atlas
from tests.test_cli import FakeOllama

HAS_MCP = importlib.util.find_spec("mcp") is not None
ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(HAS_MCP, "requires the dependency-free environment")
class OptionalDependencyTests(unittest.TestCase):
    def test_missing_sdk_gives_install_instructions_without_breaking_core(self):
        process = subprocess.run([sys.executable, "-m", "local_ai_doctor.mcp_server"],
                                 cwd=ROOT, capture_output=True, text=True, timeout=10)
        self.assertEqual(process.returncode, 2)
        self.assertEqual(process.stdout, "")
        self.assertIn('pip install ".[mcp]"', process.stderr)
        self.assertNotIn("Traceback", process.stderr)


@unittest.skipUnless(HAS_MCP, "install .[mcp] to run the MCP protocol tests")
class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    @asynccontextmanager
    async def open_session(self, env):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        parameters = StdioServerParameters(
            command=sys.executable, args=["-B", "-m", "local_ai_doctor.mcp_server", "--skip-torch"],
            cwd=ROOT, env=env,
        )
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as log:
            async with (
                stdio_client(parameters, errlog=log) as (read, write),
                ClientSession(read, write, read_timeout_seconds=timedelta(seconds=45)) as session,
            ):
                initial = await asyncio.wait_for(session.initialize(), 15)
                self.assertEqual(initial.serverInfo.version, __version__)
                yield session

    async def test_stdio_discovery_and_offline_lookup(self):
        async with self.open_session({"OLLAMA_HOST": "http://private-host.invalid"}) as session:
            tools = {tool.name: tool for tool in (await session.list_tools()).tools}
            self.assertEqual(set(tools), {"diagnose_local_ai", "lookup_atlas_error"})
            for tool in tools.values():
                self.assertTrue(tool.annotations.readOnlyHint)
                self.assertFalse(tool.annotations.destructiveHint)
                self.assertFalse(tool.annotations.openWorldHint)
                self.assertFalse(tool.inputSchema["additionalProperties"])
            match = await session.call_tool("lookup_atlas_error", {
                "message": "CUDA out of memory. Tried to allocate 2 MiB. Private token is secret-fixture.",
            })
            self.assertFalse(match.isError)
            self.assertEqual(match.structuredContent["matches"][0]["id"], "pytorch-cuda-out-of-memory")
            self.assertEqual(json.loads(match.content[0].text), match.structuredContent)
            self.assertNotIn("secret-fixture", match.model_dump_json())
            no_match = await session.call_tool("lookup_atlas_error", {"message": "HTTP 500 Internal Server Error"})
            self.assertEqual(no_match.structuredContent, {"matches": []})

    async def test_stdio_rejects_paths_commands_urls_and_oversized_inputs(self):
        async with self.open_session({}) as session:
            with tempfile.TemporaryDirectory() as directory:
                report = str(Path(directory) / "private-doctor-report.md")
                cases = [
                    ("diagnose_local_ai", {"report_path": report}),
                    ("diagnose_local_ai", {"command": "secret-fixture", "url": "http://private-host.invalid"}),
                    ("lookup_atlas_error", {"message": "valid", "path": report}),
                    ("lookup_atlas_error", {"message": "valid", "platform": "secret-fixture"}),
                    ("lookup_atlas_error", {"message": {"secret-fixture": "data"}}),
                    ("lookup_atlas_error", {"message": "secret-fixture" * atlas.MESSAGE_LIMIT}),
                    ("secret-fixture", {}),
                ]
                for tool, payload in cases:
                    with self.subTest(tool=tool, keys=list(payload)):
                        response = await session.call_tool(tool, payload)
                        self.assertTrue(response.isError)
                        self.assertNotIn("secret-fixture", response.model_dump_json())
                        self.assertNotIn("private-doctor-report.md", response.model_dump_json())
                self.assertFalse(Path(report).exists())

    def start_ollama(self, handler=FakeOllama):
        FakeOllama.calls = []
        FakeOllama.mode = "ollama"
        server = HTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        return server

    async def test_stdio_returns_sanitised_live_loopback_diagnosis(self):
        server = self.start_ollama()
        async with self.open_session({
            "OLLAMA_HOST": f"127.0.0.1:{server.server_port}",
            "CUDA_PATH": os.path.join("fixture-private", "cuda"),
            "HTTP_PROXY": "http://private-proxy.invalid",
        }) as session:
            response = await asyncio.wait_for(session.call_tool("diagnose_local_ai", {}), 30)
            self.assertFalse(response.isError)
            self.assertEqual(FakeOllama.calls, ["/api/version", "/api/tags", "/api/ps"])
            data = response.structuredContent
            self.assertEqual(data["schema_version"], 1)
            self.assertIsInstance(data["atlas"], list)
            rows = {check["key"]: check for check in data["checks"]}
            self.assertEqual(rows["ollama_api"]["status"], "PASS")
            self.assertIn("60% CPU / 40% GPU", rows["ollama_placement"]["evidence"])
            self.assertIn("skipped", rows["torch"]["evidence"])
            for secret in ("fixture-private", "private-organisation", "private-digest", "private-proxy", "127.0.0.1"):
                self.assertNotIn(secret, response.model_dump_json())

    async def test_stdio_leaves_non_loopback_ollama_unprobed(self):
        async with self.open_session({"OLLAMA_HOST": "http://secret-fixture.invalid:12345"}) as session:
            response = await asyncio.wait_for(session.call_tool("diagnose_local_ai", {}), 30)
            self.assertFalse(response.isError)
            rows = {row["key"]: row for row in response.structuredContent["checks"]}
            self.assertEqual(rows["ollama_api"]["status"], "UNKNOWN")
            self.assertEqual(rows["ollama_port"]["evidence"], "No TCP probe attempted.")
            self.assertNotIn("secret-fixture", response.model_dump_json())

    async def test_stdio_does_not_start_overlapping_diagnostics(self):
        entered = threading.Event()
        release = threading.Event()

        class WaitingOllama(FakeOllama):
            def do_GET(self):
                if self.path == "/api/version":
                    entered.set()
                    release.wait(5)
                super().do_GET()

        server = self.start_ollama(WaitingOllama)
        async with self.open_session({"OLLAMA_HOST": f"127.0.0.1:{server.server_port}"}) as session:
            pending = asyncio.create_task(session.call_tool("diagnose_local_ai", {}))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 20))
                overlap = await asyncio.wait_for(session.call_tool("diagnose_local_ai", {}), 5)
                self.assertTrue(overlap.isError)
                self.assertIn("already running", overlap.content[0].text)
            finally:
                release.set()
                await asyncio.wait_for(pending, 25)
            self.assertEqual(FakeOllama.calls, ["/api/version", "/api/tags", "/api/ps"])
