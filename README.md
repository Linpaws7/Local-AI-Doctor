# Local AI Doctor

Find out why Ollama or PyTorch cannot see your GPU, why Ollama refuses a connection, or why a model ended up on the CPU. Run one Python command to check the machine and get the next troubleshooting steps.

**Zero-dependency CLI · Windows-first · Read-only checks · Optional MCP**

## Quick start

Download and extract the release ZIP. Open a terminal in the extracted `local-ai-doctor` folder. Use the Python environment that runs your workload. Python 3.11 or newer is required.

**Windows PowerShell**

```powershell
py -3 --version
py -3 -m local_ai_doctor
```

If you have already activated a virtual environment, use `python -m local_ai_doctor` to select that environment explicitly. See the [Python Windows guide](https://docs.python.org/3/using/windows.html) for launcher setup.

**Linux and macOS**

```bash
python3 --version
python3 -m local_ai_doctor
```

**Optional CLI installation**

Install in an existing virtual environment or in your Python user environment, then use `local-ai-doctor` as the command. For fully offline use, run the extracted source directly. The pip build can fetch setuptools if the build dependency is missing.

```bash
python -m pip install .
local-ai-doctor
```

## AI Error Atlas and MCP

Add `--atlas` to include relevant [AI Error Atlas](https://linpaws7.github.io/AI-Error-Atlas/) links in the terminal, Markdown report, or JSON. Links are selected from observed conditions such as Ollama connection refusal or a missing model. The doctor resolves matches offline.

```sh
python -m local_ai_doctor --atlas --report doctor-report.md
```

To let a local MCP client request the same diagnostics, install the optional extra inside a virtual environment.

```sh
python -m pip install ".[mcp]"
local-ai-doctor-mcp --version
```

The server exposes `diagnose_local_ai` and `lookup_atlas_error` over stdio. See the [MCP setup guide](docs/MCP.md) for a client configuration, supported checks, and privacy boundaries.

## Example output

These terminal captures are from v0.1.0. The first comes from a live Linux run. The second comes from a Windows fixture showing an NVIDIA driver that responds, PyTorch GPU access that fails, and a model placed entirely on CPU.

![Live Linux terminal output. Ollama refused the connection and no listener answered on the checked port.](docs/images/linux-run.png)

![Simulated Windows terminal output. NVIDIA driver and VRAM checks pass, GPU access is unavailable in PyTorch, and Ollama reports CPU-only model placement.](docs/images/windows-simulation.png)

## Common commands

| Task | Command from the extracted folder |
| --- | --- |
| Save a Markdown report | `python -m local_ai_doctor --report doctor-report.md` |
| Check whether a model is installed | `python -m local_ai_doctor --model qwen3:4b` |
| Show guidance for `UNKNOWN` checks | `python -m local_ai_doctor --verbose` |
| Skip importing PyTorch | `python -m local_ai_doctor --skip-torch` |
| Get JSON on stdout | `python -m local_ai_doctor --format json` |
| Attach related Atlas links | `python -m local_ai_doctor --atlas` |
| Return exit code 1 when a check fails | `python -m local_ai_doctor --strict` |

For `--model`, a reference without a tag is checked as `:latest`. Lookup compares the reference with names reported by the local daemon. It does not pull or load the model. `--report` creates a new Markdown file and preserves any file that already exists. The CLI exits with code 0 after completing the scan, or 1 for a reported `FAIL` when `--strict` is supplied. Usage and report-write errors exit with code 2.

## What the results mean

| Status | Meaning |
| --- | --- |
| `PASS` | The specific observation succeeded. |
| `WARNING` | A common problem is possible, or the setup may be intentional. |
| `FAIL` | A specific check failed, such as a refused connection or a PyTorch import error. |
| `UNKNOWN` | The check lacks enough evidence, was skipped, or does not apply to this setup. |

Start with the service or driver failure that matches your symptom. If the NVIDIA driver passes but PyTorch GPU access warns, check the interpreter, wheel, and visibility variables. Ollama's own placement is a separate check. Rerun while your model is resident to make that observation.

| Check | What it measures |
| --- | --- |
| Python | Version of the interpreter that ran the doctor. |
| System RAM and disk | Physical RAM, available RAM where measured, working-volume free space, and estimated free space for the Ollama model location. |
| GPU and NVIDIA | Detected graphics adapter vendors, NVIDIA driver, and free/total NVIDIA framebuffer memory where available. |
| CUDA and PyTorch | NVIDIA driver-reported CUDA version, installed PyTorch CUDA build, and reported availability for CUDA, ROCm/HIP, or Apple MPS. |
| Ollama installation and service | Common executable locations and local HTTP API responses. |
| Ollama port | Refusal, a verified Ollama listener, an unexpected listener, or an inconclusive response. |
| Ollama inventory and placement | Local model count, optional model lookup, and current CPU/GPU placement estimates for up to eight running models. |
| Environment | Presence of selected Python, CUDA, GPU-visibility, and Ollama overrides plus warnings for common device masks. |

### Interpreting the limits

- Low-memory and disk warnings use fixed heuristics of 2 GiB available RAM, 1 GiB free on every measured NVIDIA GPU, and 10 GiB free disk. Compare the findings with your model, context length, and workload.
- GPU listing is evidence of adapter discovery. PyTorch reports accelerator availability without running a model or a test kernel. NVIDIA's reported CUDA ceiling describes driver support, so consult the official compatibility rules for CUDA minor-version compatibility and individual features. [NVIDIA compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)
- Dedicated VRAM is currently measured through NVIDIA's `nvidia-smi`. Integrated GPUs can share system RAM. macOS reports total physical memory. Containers and WSL can expose a different view of devices and memory than the host.
- The Ollama checks use local HTTP endpoints. `localhost`, IPv4 loopback and IPv6 loopback are supported. Wildcard binds are mapped to loopback. A refused connection only describes the checked loopback endpoint. If a different service responds, the doctor reports a possible conflict and leaves process identification to you.
- Model storage uses the invoking user's `OLLAMA_MODELS` or `~/.ollama/models` and its nearest existing directory. A service running under a different account can use another path. Placement percentages approximate how reported bytes split using Ollama's `size` and `size_vram`. They describe allocation, not GPU utilisation or speed. [Ollama configuration and placement](https://docs.ollama.com/faq)

## Sharing a diagnostic report

```bash
python -m local_ai_doctor --report doctor-report.md
```

Review the report before pasting it into a GitHub issue. The terminal, Markdown, and JSON use the same restricted observations. They omit raw command output, private paths, usernames, hostnames, model names and digests, GPU IDs, and environment values. They retain platform and architecture, version numbers, capacity measurements, the checked loopback port number, and the names of tracked variables that are set.

The utility has no telemetry, accounts, paid APIs, or model downloads. Its HTTP calls go to loopback and do not follow redirects or use configured proxies. Probes run with normal user privileges. The doctor does not start or stop services, change settings, or install packages. It writes a report only when requested. Use `--skip-torch` to avoid importing your local PyTorch installation.

## Test coverage and platform scope

| Platform | Probe design | Recorded verification |
| --- | --- | --- |
| Windows | Win32 memory counters, CIM graphics adapter discovery, Windows installation paths, NVIDIA and Ollama probes | v0.1.0 native Windows 11 unit suite (43 passed), fresh-venv CLI install, Intel adapter, CPU-only PyTorch, and live Ollama daemon + CPU model placement, plus simulated NVIDIA/CUDA failure fixtures. |
| Linux | `/proc/meminfo`, PCI sysfs, NVIDIA and Ollama probes | Native Linux CLI and package tests, simulated NVIDIA data, and live loopback HTTP integration tests with a fake daemon. |
| macOS | `sysctl` total RAM, System Profiler graphics discovery, Apple MPS check through PyTorch | Parser and MPS rule fixtures. A native macOS CLI smoke run is included in CI. |

GitHub Actions defines core and MCP tests for Windows, Linux, and macOS. See the [validation record](docs/VALIDATION.md) for the runs completed for v0.2.0 and the earlier Windows evidence.

## Related projects

| Project | Focus |
| --- | --- |
| [MCP OS Doctor](https://github.com/brenordv/mcp-os-doctor) | General Windows system health, hardware sensors, event logs and processes through read-only MCP. |
| [GPU MCP Server](https://github.com/pmady/gpu-mcp-server) | NVIDIA utilisation, memory, temperature, power and per-process metrics. |
| [Context7](https://github.com/upstash/context7) | Current library documentation and examples for AI clients. |
| [PyTorch `collect_env`](https://github.com/pytorch/pytorch/blob/main/torch/utils/collect_env.py) | Collects PyTorch environment details for framework troubleshooting. |
| [NVIDIA CUDA Samples](https://github.com/NVIDIA/cuda-samples) | Includes CUDA runtime examples such as `deviceQuery` for device properties. |
| [Spark Doctor](https://github.com/joeynyc/spark-doctor) | Diagnoses NVIDIA DGX Spark hardware and supported inference stacks. |
| [Ollama troubleshooting](https://github.com/ollama/ollama/blob/main/docs/troubleshooting.mdx) | Explains service logs and hardware-specific troubleshooting. |

Local AI Doctor gives a support thread or assistant evidence from the same machine about the Python runtime, GPU access, Ollama connectivity, and current model placement. It pairs specific findings with troubleshooting entries for the errors those findings can help explain.

## Contributing

Run the zero-dependency test suite from the repository root.

```bash
python -m unittest discover -v
```

Install `.[mcp]` before running the suite to include the subprocess protocol tests. See [CONTRIBUTING.md](CONTRIBUTING.md) for reporting issues, adding probes, and testing platform-specific changes. Local AI Doctor is released under the [MIT License](LICENSE).

<!-- mcp-name: io.github.Linpaws7/local-ai-doctor -->
