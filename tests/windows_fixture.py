"""Run a labelled Windows failure simulation via python -m tests.windows_fixture."""

import os
from pathlib import Path
from unittest.mock import patch

from local_ai_doctor import cli, checks, probes


def simulated_windows():
    def request(_host, _port, route):
        records = {
            "/api/version": {"version": "0.9.6"},
            "/api/tags": {"models": [{"name": "fixture/private-model:latest"}]},
            "/api/ps": {"models": [{"name": "fixture/private-model:latest",
                                     "size": 4 * probes.GIB, "size_vram": 0}]},
        }
        return probes.Response("ok", records[route], connected=True)

    with (
        patch.object(checks.platform, "system", return_value="Windows"),
        patch.object(checks.platform, "machine", return_value="AMD64"),
        patch.object(checks.sys, "version_info", (3, 12, 16)),
        patch.dict(os.environ, {
            "CUDA_VISIBLE_DEVICES": "-1",
            "CUDA_PATH": r"C:\Users\DemoPrivate\cuda",
            "OLLAMA_MODELS": r"C:\Users\DemoPrivate\models",
            "OLLAMA_HOST": "http://127.0.0.1:11434",
            "PRIVATE_TOKEN": "fixture-private-key",
        }, clear=True),
        patch.object(checks, "Path") as mock_path,
        patch.object(probes, "read_memory", return_value=probes.Memory(32 * probes.GIB, 15 * probes.GIB)),
        patch.object(probes, "disk_free", side_effect=[40 * probes.GIB, 64 * probes.GIB]),
        patch.object(probes, "read_adapters", return_value=("Intel", "NVIDIA")),
        patch.object(probes, "read_nvidia", return_value=probes.Nvidia(
            "ok", "576.52", "12.9", ((12288, 8192),))),
        patch.object(probes, "read_torch", return_value=probes.Torch("ok", "2.7.0", "12.8")),
        patch.object(probes, "find_program", return_value=str(Path("fixture-ollama"))),
        patch.object(probes, "request", side_effect=request),
    ):
        mock_path.return_value.is_absolute.return_value = True
        return checks.diagnose(expected_model="fixture/private-model")


if __name__ == "__main__":
    print("SIMULATED WINDOWS RUN (fixture data)\n")
    print(cli.text_report(simulated_windows()))
