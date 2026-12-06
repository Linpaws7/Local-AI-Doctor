# Validation record

## v0.2.0

This update is based on the published Local AI Doctor commit `846d292d769eb1f0ceeccf7ef2c752026134bf83`. The recorded v0.2.0 runs below use Linux. The Windows results in the next section are for v0.1.0.

| Check | Observed result |
| --- | --- |
| Core suite on Linux, Python 3.11.18, 3.12.16 and 3.13.5 | 55 passed on each interpreter. Five MCP protocol tests and one native Windows test skipped. |
| MCP suite on Linux, Python 3.11.18 and 3.12.16 | 59 passed on each interpreter. The dependency-free install error test and one native Windows test skipped. Tested SDK 1.29.0 and 1.30.0 on Python 3.12, and SDK 1.30.0 on Python 3.11. |
| Fresh virtual environments | Installed the core wheel without dependencies and checked the CLI. Installed the MCP extra and invoked both tools from a separate process using the installed package. |
| MCP and probe boundaries | Exercised tool discovery, invalid argument rejection, secret omission, a live loopback fixture, a non-loopback endpoint, concurrent requests, and a stalled HTTP response. |
| AI Error Atlas | Verified all 16 entry IDs against the deployed catalog and pinned GitHub source. |
| GitHub Actions | Validated the workflow configuration locally. Native Windows and macOS CI for v0.2.0 remain pending. |

These runs used no paid APIs. No hardware-backed GPU inference or desktop MCP client was exercised for v0.2.0.

## v0.1.0 historical record

Release version 0.1.0. Updated 6 December 2026 after native Windows validation.

The live Windows runs were performed on a Windows x86-64 machine with an Intel integrated GPU (Intel Iris Xe), a CPU-only PyTorch build (`2.12.1+cpu`), and a live Ollama daemon (`0.40.17`). Earlier Linux runs from 5 December 2026 used a Linux workspace without GPU, PyTorch, or Ollama. Native macOS, NVIDIA CUDA hardware, AMD ROCm, and Apple MPS validation remain open. The Windows terminal screenshot in `docs/images/` comes from the labelled deterministic fixture.

## Completed runs

| Check | Observed result |
| --- | --- |
| Test suite on Windows 11, Python 3.11.7 | 43 passed, 0 skipped (including `test_native_windows_memory_api`). |
| Native Windows CLI (`python -m local_ai_doctor`) | Verified live Windows RAM, working disk, `OLLAMA_MODELS` volume disk, Intel adapter detection, CPU-only PyTorch warning, Ollama CLI and port `11434` HTTP API (`0.40.17`), 1 local model (`--model` pass/fail), and live CPU-only model placement (`1 loaded. #1 CPU only.`) matching `ollama ps` (`100% CPU`). |
| Fresh virtual environment on Windows, Python 3.11.7 | Built and installed the package (`local-ai-doctor==0.1.0`), verified `local-ai-doctor --version` outside the source directory, tested `--strict`, `--skip-torch`, `--format json`, `--report`, invalid `--model` (exit 2), existing report refusal (exit 2), missing model (`--strict` exit 1), and `https://` `OLLAMA_HOST` handling. |
| Sanitisation audit of Windows Markdown and JSON reports | Confirmed absence of local usernames, private drive/directory paths (`OLLAMA_MODELS` value), GPU model strings, and local model names or digests. |
| Test suite on Linux, Python 3.12.16 and 3.13.5 (5 December 2026) | 42 passed. One native Windows test skipped. |
| Fresh virtual environment on Linux, Python 3.12.16 (5 December 2026) | Built the wheel with local tooling, installed it without fetching dependencies, and ran the installed CLI outside the source directory. Verified JSON output and created a Markdown report. |
| Native Linux CLI (5 December 2026) | Checked live RAM, disk, Python, and a refused connection on the default Ollama port. No GPU, PyTorch, or Ollama daemon was present. |
| Terminal images | Rendered CLI output from the live Linux run and the labelled Windows simulation as PNG. |

## Reproduce

```bash
python -m unittest discover -v
python -m local_ai_doctor --report doctor-report.md
python -m tests.windows_fixture
```

The test suite includes real HTTP requests to a temporary server bound to loopback. The server emulates Ollama inventory and placement responses, an occupied port, redirects, and a partially working API. Other tests simulate connection refusal and timeouts. Windows-specific tests exercise the Win32 memory layout, a mocked kernel call, and (when invoked on Windows) the live Win32 `GlobalMemoryStatusEx` API.

## Remaining hardware gaps

- **NVIDIA GPU / `nvidia-smi` / CUDA PyTorch**: Tested via XML and compatibility fixtures, not on physical NVIDIA hardware.
- **AMD ROCm/HIP and Apple MPS**: Tested via parser and rule fixtures only; no live ROCm or macOS host validation recorded.
- **Partial GPU/CPU split in live Ollama**: Verified `100% CPU` placement against live Ollama and partial split (`60% CPU / 40% GPU`) against the loopback test server; hardware-backed partial GPU offload remains unverified.
