"""Interpret observations without disclosing raw machine or service data."""

from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from . import probes as p

PYTHON_DOC = "https://www.python.org/downloads/"
DISK_DOC = "https://docs.python.org/3/library/shutil.html#shutil.disk_usage"
OLLAMA_FAQ = "https://docs.ollama.com/faq"
OLLAMA_SETUP = "https://ollama.com/download"
OLLAMA_WINDOWS = "https://docs.ollama.com/windows"
OLLAMA_GPU = "https://docs.ollama.com/gpu"
OLLAMA_HELP = "https://docs.ollama.com/troubleshooting"
OLLAMA_TAGS = "https://docs.ollama.com/api/tags"
OLLAMA_RUNNING = "https://docs.ollama.com/api/ps"
NVIDIA_SMI = "https://docs.nvidia.com/deploy/nvidia-smi/index.html"
CUDA_DOC = "https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html"
TORCH_INSTALL = "https://pytorch.org/get-started/locally/"
TORCH_MPS = "https://docs.pytorch.org/docs/stable/notes/mps.html"
ENV_KEYS = (
    "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONPATH", "CUDA_PATH", "CUDA_HOME",
    "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES", "OLLAMA_HOST",
    "OLLAMA_MODELS", "OLLAMA_LLM_LIBRARY", "OLLAMA_VULKAN",
)
GPU_MASKS = set(ENV_KEYS[5:10])
GPU_VENDORS = ("NVIDIA", "AMD", "Intel", "Apple", "Other")
SYSTEMS = {
    "Windows": "Windows", "Linux": "Linux", "Darwin": "macOS",
}
ARCHITECTURES = {
    "amd64": "x86-64", "x86_64": "x86-64", "arm64": "ARM64", "aarch64": "ARM64",
    "x86": "x86", "i386": "x86", "i686": "x86", "armv7l": "ARM",
}


@dataclass(frozen=True)
class Check:
    key: str
    name: str
    status: str
    evidence: str
    docs: str
    cause: str = ""
    fix: str = ""
    atlas_id: str | None = None


@dataclass(frozen=True)
class Diagnosis:
    system: str
    architecture: str
    checks: tuple[Check, ...]


def quantity(size: int, unit: int = p.GIB) -> str:
    return f"{size / unit:.1f} {'GiB' if unit == p.GIB else 'MiB'}"


def python_check() -> Check:
    version = ".".join(str(part) for part in sys.version_info[:3])
    if sys.version_info < (3, 11):
        return Check("python", "Python", "FAIL", f"Python {version} is below the required version.",
                     PYTHON_DOC, "Local AI Doctor requires Python 3.11 or newer.",
                     "Run the doctor with a supported Python interpreter.")
    return Check("python", "Python", "PASS", f"Python {version}.", PYTHON_DOC)


def memory_check(system: str, memory: p.Memory | None) -> Check:
    docs = {
        "Windows": "https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-globalmemorystatusex",
        "Linux": "https://docs.kernel.org/filesystems/proc.html",
        "Darwin": "https://support.apple.com/en-euro/guide/activity-monitor/-actmntr1004/mac",
    }.get(system, OLLAMA_GPU)
    base = Check("ram", "System RAM", "UNKNOWN", "RAM could not be measured.", docs,
                 "This platform or environment may not expose physical memory counters.",
                 "Check your operating system's memory monitor.")
    if memory is None or memory.total <= 0:
        return base
    total = f"{quantity(memory.total)} total"
    if memory.available is None:
        return replace(base, evidence=f"{total}; available RAM was not measured.")
    evidence = f"{quantity(memory.available)} available / {total}."
    if memory.available < 2 * p.GIB:
        return replace(base, status="WARNING", evidence=evidence,
                       cause="Low available RAM can stall or prevent a model from loading.",
                       fix="Close other workloads or use a smaller model or context window.")
    return replace(base, status="PASS", evidence=evidence, cause="", fix="")


def storage_checks(system: str, model_path: str | None) -> tuple[Check, Check]:
    try:
        cwd_free = p.disk_free(Path.cwd(), system)
    except OSError:
        cwd_free = None
    try:
        models = Path(os.path.expandvars(model_path)).expanduser() if model_path else Path.home() / ".ollama" / "models"
        model_free = p.disk_free(models, system, existing_ancestor=True) if models.is_absolute() else None
    except (OSError, RuntimeError, ValueError):
        model_free = None

    def check(key: str, label: str, free: int | None, docs: str) -> Check:
        if free is None:
            return Check(key, label, "UNKNOWN", "Free disk space could not be measured.", docs,
                         "The location may be inaccessible, relative, or a network path.",
                         "Check the target volume and use an absolute local OLLAMA_MODELS path if set.")
        evidence = f"{quantity(free)} free."
        if free < 10 * p.GIB:
            return Check(key, label, "WARNING", evidence, docs,
                         "A model download or an unpacked model may exceed the free space.",
                         "Compare the model size with free disk space and choose a suitable volume.")
        return Check(key, label, "PASS", evidence, docs)

    return (check("disk_working", "Working disk", cwd_free, DISK_DOC),
            check("disk_models", "Ollama model disk", model_free, OLLAMA_FAQ))


def adapter_check(system: str, vendors: tuple[str, ...] | None, nvidia: p.Nvidia,
                  arch: str) -> Check:
    if nvidia.devices and (vendors is None or "NVIDIA" not in vendors):
        vendors = (*(vendors or ()), "NVIDIA")
    if system == "Darwin" and arch == "ARM64" and (vendors is None or "Apple" not in vendors):
        vendors = (*(vendors or ()), "Apple")
    if vendors:
        evidence = ", ".join(vendor for vendor in GPU_VENDORS if vendor in vendors)
        return Check("gpu", "Graphics adapters", "PASS", f"Detected adapter vendors: {evidence}.", OLLAMA_GPU)
    return Check("gpu", "Graphics adapters", "UNKNOWN", "No graphics adapter was observed.", OLLAMA_GPU,
                 "A VM, container, WSL environment or unsupported adapter may hide the host GPU.",
                 "Check the host GPU and whether it is exposed to this environment.")


def nvidia_checks(nvidia: p.Nvidia, vendors: tuple[str, ...] | None) -> tuple[Check, Check]:
    detected = vendors is not None and "NVIDIA" in vendors
    driver = Check("nvidia", "NVIDIA driver", "UNKNOWN", "NVIDIA driver version is unavailable.", NVIDIA_SMI,
                   "The driver or nvidia-smi may be absent, inaccessible or unneeded on this system.",
                   "If you expect an NVIDIA GPU, run nvidia-smi on the host and check driver visibility.")
    if nvidia.driver and nvidia.devices:
        driver = replace(driver, status="PASS", evidence=f"Driver {nvidia.driver}; {len(nvidia.devices)} device(s).",
                         cause="", fix="")
    elif nvidia.state == "error" and (detected or nvidia.code in {8, 9, 10, 12, 15}):
        driver = replace(driver, status="FAIL", evidence=f"nvidia-smi exited with code {nvidia.code}.",
                         cause="NVIDIA hardware, driver initialization or NVML may be unavailable.",
                         fix="Check nvidia-smi on the host and verify the installed NVIDIA driver.",
                         atlas_id="cuda-initialization-error" if nvidia.code in {9, 12} else None)
    elif detected or nvidia.state not in {"ok", "missing"}:
        evidence = {
            "ok": "nvidia-smi did not return both a driver version and a device.",
            "missing": "An NVIDIA adapter was detected but nvidia-smi was not found.",
            "timeout": "nvidia-smi timed out.",
            "error": "nvidia-smi returned an error.",
            "invalid": "nvidia-smi returned an unrecognized response.",
            "unavailable": "nvidia-smi could not be started.",
        }.get(nvidia.state, driver.evidence)
        driver = replace(driver, status="WARNING", evidence=evidence)

    rows = []
    for index, (total, free) in enumerate(nvidia.devices[:8], 1):
        if total is not None and total > 0:
            free_text = f"{free} MiB free" if free is not None else "free capacity unavailable"
            rows.append(f"GPU {index}: {free_text} / {total} MiB total")
    if rows:
        more = f"; showing up to 8 of {len(nvidia.devices)} devices" if len(nvidia.devices) > 8 else ""
        vram = Check("vram", "GPU memory", "PASS", "; ".join(rows) + more + ".", NVIDIA_SMI)
        if all(total is not None and free is not None and free < 1024 for total, free in nvidia.devices):
            vram = replace(vram, status="WARNING",
                           cause="Every reported NVIDIA GPU currently has less than 1 GiB free.",
                           fix="Check existing GPU workloads and compare free VRAM with the model and context requirements.",
                           atlas_id="cuda-out-of-memory")
    else:
        vram = Check("vram", "GPU memory", "UNKNOWN", "Dedicated VRAM was not measured.", NVIDIA_SMI,
                     "The probe measures NVIDIA framebuffer memory where exposed. Some GPUs use shared RAM.",
                     "Use the GPU vendor's memory monitor, or check Ollama placement for a running model.")
    return driver, vram


def torch_check(torch: p.Torch, system: str) -> Check:
    default = Check("torch", "PyTorch GPU", "UNKNOWN", "PyTorch GPU availability was not determined.", TORCH_INSTALL,
                    "The selected interpreter may lack an accessible PyTorch installation.",
                    "Run the doctor with the Python interpreter that launches your workload.")
    if torch.state == "skipped":
        return replace(default, evidence="PyTorch probe skipped by request.", cause="The launch command included --skip-torch.")
    if torch.state == "isolated_missing":
        return replace(default, evidence="PyTorch is unavailable to this isolated Python subprocess.",
                       cause="The MCP probe ignores user-site packages and PYTHONPATH.",
                       fix="Install PyTorch in the MCP virtual environment or run the CLI in your workload environment.")
    if torch.state == "missing":
        return replace(default, evidence="PyTorch is not installed in this Python environment.",
                       cause="This interpreter cannot find PyTorch. Ollama runs independently of PyTorch.",
                       fix="If your workload uses PyTorch, activate its environment or follow the official install selector.")
    if torch.state == "import_error":
        return replace(default, status="FAIL", evidence="PyTorch was found but could not be imported.",
                       cause="A native dependency may be missing, or the wheel may not match this interpreter.",
                       fix="Try importing torch in the same environment and check the official wheel requirements.")
    if torch.state != "ok":
        return replace(default, evidence="The PyTorch probe timed out." if torch.state == "timeout"
                       else "PyTorch GPU probing did not complete.",
                       cause="Import, device initialization, or a broken Python environment may have interrupted the probe.")
    prefix = f"PyTorch {torch.version}" if torch.version else "PyTorch"
    if torch.cuda or torch.mps:
        backends = []
        if torch.cuda:
            backend = "ROCm/HIP" if torch.hip_build else "CUDA"
            backends.append(f"{backend} available ({torch.devices} reported device(s))")
        if torch.mps:
            backends.append("Apple MPS available")
        return Check("torch", "PyTorch GPU", "PASS", f"{prefix}: {', '.join(backends)}.",
                     TORCH_MPS if torch.mps else TORCH_INSTALL)
    if torch.cuda_build:
        build = f"CUDA build {torch.cuda_build}"
    elif torch.hip_build:
        build = f"ROCm build {torch.hip_build}"
    else:
        build = "no CUDA/ROCm build reported"
    fix = "Check the selected wheel, accelerator driver and visibility variables for this Python environment."
    if system == "Darwin":
        fix = "Check the MPS requirements and verify that the Python and PyTorch builds match your Mac."
    return Check("torch", "PyTorch GPU", "WARNING", f"{prefix}: no usable CUDA, ROCm or MPS reported ({build}).",
                 TORCH_MPS if system == "Darwin" else TORCH_INSTALL,
                 "CPU-only builds, incompatible drivers or device masking can cause this. CPU workloads can still work.",
                 fix, atlas_id=(
                     "pytorch-cpu-only-build" if system != "Darwin" and not (torch.cuda_build or torch.hip_build) else None))


def cuda_check(nvidia: p.Nvidia, torch: p.Torch) -> Check:
    ceiling, build = nvidia.cuda_ceiling, torch.cuda_build
    evidence = f"Driver-reported CUDA ceiling: {ceiling or 'unavailable'}. PyTorch CUDA build: {build or 'unavailable'}."
    if not ceiling or not build:
        return Check("cuda", "CUDA compatibility", "UNKNOWN", evidence, CUDA_DOC,
                     "Both a driver-reported CUDA ceiling and a CUDA-enabled PyTorch build are needed for this comparison.",
                     "For NVIDIA CUDA, check the driver and select the appropriate PyTorch build. Ollama has its own runtime.")
    build_series = tuple(int(part) for part in (build + ".0").split(".")[:2])
    driver_series = tuple(int(part) for part in (ceiling + ".0").split(".")[:2])
    if build_series > driver_series and not torch.cuda:
        return Check("cuda", "CUDA compatibility", "WARNING", evidence, CUDA_DOC,
                     "PyTorch reports unavailable CUDA and its build targets a newer CUDA version than the driver reports. "
                     "NVIDIA minor-version compatibility can apply in some cases.",
                     "Check NVIDIA's driver requirements for this wheel and try a supported driver and wheel combination.",
                     atlas_id="cuda-insufficient-driver")
    if not torch.cuda:
        return Check("cuda", "CUDA compatibility", "UNKNOWN", evidence, CUDA_DOC,
                     "The version comparison shows no ceiling mismatch, but PyTorch did not report CUDA available.",
                     "Check GPU visibility, the wheel and driver, then rerun the diagnosis.")
    return Check("cuda", "CUDA compatibility", "PASS",
                 f"{evidence} PyTorch reports CUDA available; kernel execution was not tested.", CUDA_DOC)


def environment_check(environ: dict[str, str]) -> Check:
    present = [key for key in ENV_KEYS if key in environ]
    masks = [key for key in present if key in GPU_MASKS and environ[key].strip().lower() in {"", "-1", "none", "void"}]
    evidence = f"Set: {', '.join(present)}." if present else "No tracked overrides are set."
    if masks:
        return Check("env", "Environment overrides", "WARNING", evidence, OLLAMA_GPU,
                     f"{', '.join(masks)} may hide accelerators for programs launched from this environment.",
                     "Review GPU visibility settings in the environment of the workload and the Ollama service.")
    return Check("env", "Environment overrides", "PASS", evidence, OLLAMA_FAQ)


def model_list(response: p.Response) -> list[dict] | None:
    models = (response.data or {}).get("models")
    if response.state == "ok" and isinstance(models, list) and all(isinstance(model, dict) for model in models):
        return models
    return None


def ollama_version(response: p.Response) -> bool:
    value = (response.data or {}).get("version")
    return response.state == "ok" and isinstance(value, str) and bool(p.OLLAMA_VERSION.fullmatch(value))


def ollama_checks(endpoint: p.Endpoint, installed: bool, system: str,
                  expected_model: str | None = None) -> tuple[Check, ...]:
    found = ollama_inventory(endpoint, installed, system)
    if expected_model is None:
        return found.checks
    return (*found.checks[:4], expected_model_check(found.models, expected_model), found.checks[4])


@dataclass(frozen=True)
class OllamaInventory:
    checks: tuple[Check, ...]
    models: list[dict] | None = None


def expected_model_check(models: list[dict] | None, expected: str) -> Check:
    if ":" not in expected.rsplit("/", 1)[-1]:
        expected += ":latest"
    base = Check("ollama_expected_model", "Requested model", "UNKNOWN",
                 "The requested model could not be checked.", OLLAMA_TAGS,
                 "The local model listing was unavailable or lacked model identifiers.",
                 "Check the local service and compare the model reference with ollama list.")
    if models is None:
        return base
    names = {name.casefold() for model in models for key in ("name", "model")
             if isinstance(name := model.get(key), str)}
    if expected.casefold() in names:
        return replace(base, status="PASS", evidence="The requested model is listed by this local daemon.",
                       cause="", fix="")
    if any(not any(isinstance(model.get(key), str) and model[key] for key in ("name", "model"))
           for model in models):
        return base
    return replace(base, status="FAIL", evidence="The requested model is missing from this local daemon.",
                   cause="The model tag may differ, or the model may be stored by another Ollama instance.",
                   atlas_id="ollama-missing-model")


def ollama_inventory(endpoint: p.Endpoint, installed: bool, system: str) -> OllamaInventory:
    install = (Check("ollama_cli", "Ollama installation", "PASS", "Ollama executable found.", OLLAMA_SETUP)
               if installed else Check("ollama_cli", "Ollama installation", "WARNING",
                                       "Ollama executable was not found on PATH or in the checked installation folders.",
                                       OLLAMA_WINDOWS if system == "Windows" else OLLAMA_SETUP,
                                       "Ollama may be missing, installed elsewhere or served from a container.",
                                       "If you need a local CLI, install Ollama or reopen the terminal after installation."))
    service = Check("ollama_api", "Ollama service", "UNKNOWN", "Ollama could not be verified.", OLLAMA_HELP,
                    "The local HTTP check could not confirm an Ollama API.",
                    "Check the Ollama service and its local HTTP configuration.")
    port = Check("ollama_port", "Ollama port", "UNKNOWN", "Local listener could not be classified.", OLLAMA_FAQ,
                 "No conclusive TCP or HTTP result was available.",
                 "Check the listener on the configured port using your operating system's network tools.")
    tags = Check("ollama_models", "Installed models", "UNKNOWN", "Model inventory unavailable.", OLLAMA_TAGS,
                 "The model listing endpoint could not be verified.",
                 "Check the local service, then run ollama list.")
    placement = Check("ollama_placement", "Model placement", "UNKNOWN", "Running model allocation unavailable.",
                      OLLAMA_RUNNING, "The runtime listing endpoint could not be verified.",
                      "Check the local service and run ollama ps.")
    if endpoint.state != "ok":
        status = "WARNING" if endpoint.state == "invalid" else "UNKNOWN"
        reason = {
            "invalid": "OLLAMA_HOST has an invalid host, URL or port.",
            "unsupported": "OLLAMA_HOST uses HTTPS; only local plain HTTP is checked.",
            "remote": "OLLAMA_HOST is not a loopback address or a wildcard bind.",
        }[endpoint.state]
        return OllamaInventory((install, replace(service, status=status, evidence=reason,
                                 cause="The configured endpoint was left unprobed.",
                                 fix="Run this check on the Ollama host using its local HTTP listener."),
                replace(port, evidence="No TCP probe attempted."), tags, placement))

    host = "127.0.0.1" if endpoint.host == "localhost" else endpoint.host
    number = endpoint.port
    version = p.request(host, number, "/api/version")
    if endpoint.host == "localhost" and version.state == "refused":
        host = "::1"
        fallback = p.request(host, number, "/api/version")
        if fallback.state not in {"io_error", "refused"} or fallback.connected:
            version = fallback

    if version.state == "refused":
        return OllamaInventory((install, replace(service, status="FAIL", evidence=f"Connection refused on local port {number}.",
                                 cause="Ollama may be stopped or listening on a different address or port.",
                                 fix="Open the Ollama app or start ollama serve if needed. Confirm OLLAMA_HOST.",
                                 atlas_id="ollama-connection-refused"),
                replace(port, status="PASS", evidence=f"No listener answered at the checked loopback address on port {number}.",
                        cause="", fix=""), tags, placement))
    if version.state in {"timeout", "io_error"}:
        reason = "timed out" if version.state == "timeout" else "failed with an I/O error"
        return OllamaInventory((install, replace(service, status="WARNING", evidence=f"The local request {reason} on port {number}.",
                                 cause="A service may be stalled, or the local connection may have been interrupted.",
                                 fix="Check the local listener and Ollama troubleshooting logs, then retry."),
                replace(port, evidence=f"TCP {'connected' if version.connected else 'could not be confirmed'} on port {number}."),
                tags, placement))
    if not ollama_version(version):
        reason = f"HTTP {version.status}" if version.status else "an unexpected response"
        return OllamaInventory((install, replace(service, status="FAIL", evidence=f"The version endpoint returned {reason}.",
                                 cause="A different service, local proxy or incompatible Ollama endpoint may be responding.",
                                 fix="Check OLLAMA_HOST and identify the listener before restarting or moving services."),
                replace(port, status="WARNING", evidence=f"A listener occupies port {number}; Ollama was not confirmed.",
                        cause="An existing process may prevent Ollama from binding here.",
                        fix="Identify the listener through Task Manager and netstat -ano on Windows, or use lsof/ss where available."),
                tags, placement))

    found = model_list(p.request(host, number, "/api/tags"))
    if found is not None:
        release = numeric_ollama_release((version.data or {})["version"])
        service = replace(service, status="PASS", evidence=f"Local Ollama API responded on port {number} (version {release}).",
                          cause="", fix="")
        port = replace(port, status="PASS", evidence=f"Port {number} answered with Ollama API responses.", cause="", fix="")
        if found:
            tags = replace(tags, status="PASS", evidence=f"{len(found)} model(s) listed by the local daemon.",
                           cause="", fix="")
        else:
            tags = replace(tags, status="WARNING", evidence="The daemon reports zero installed models.",
                           cause="This Ollama instance has an empty inventory or uses a different model location.",
                           fix="Check OLLAMA_MODELS and confirm you are using the expected Ollama instance.")
    else:
        service = replace(service, status="WARNING", evidence=f"Local version endpoint answered on port {number}; model listing failed.",
                          cause="A partial or incompatible API, proxy or unhealthy daemon may be responding.",
                          fix="Check the Ollama troubleshooting logs and compare the version and listing endpoints.")
        port = replace(port, evidence=f"Port {number} has a listener with partial Ollama API evidence.")

    running = model_list(p.request(host, number, "/api/ps"))
    if running is not None:
        placement = running_check(placement, running)
    return OllamaInventory((install, service, port, tags, placement), found)


def numeric_ollama_release(version: str) -> str:
    return version.split("-")[0].split("+")[0]


def running_check(check: Check, models: list[dict]) -> Check:
    if not models:
        return replace(check, evidence="No model is currently loaded.",
                       cause="CPU/GPU placement is observable only while a model is resident.",
                       fix="Rerun the doctor while your own Ollama model is loaded.")
    rows = []
    cpu_only = False
    missing = False
    for index, model in enumerate(models[:8], 1):
        total, vram = p.measure_int(model.get("size")), p.measure_int(model.get("size_vram"))
        if total is None or total == 0 or vram is None or vram > total:
            rows.append(f"#{index} placement unavailable")
            missing = True
        elif vram == 0:
            rows.append(f"#{index} CPU only")
            cpu_only = True
        elif vram == total:
            rows.append(f"#{index} GPU only")
        else:
            percent = max(1, min(99, round(100 * vram / total)))
            rows.append(f"#{index} ~{100 - percent}% CPU / {percent}% GPU")
    evidence = f"{len(models)} loaded. " + "; ".join(rows) + "."
    if len(models) > 8:
        evidence += " Showing the first 8."
    if cpu_only:
        return replace(check, status="WARNING", evidence=evidence,
                       cause="At least one model is entirely on CPU. This may be intentional, or GPU support or memory may be insufficient.",
                       fix="If you expected GPU allocation, check hardware support, available GPU memory and service configuration.")
    if missing:
        return replace(check, evidence=evidence,
                       cause="The daemon omitted or returned inconsistent allocation data for at least one model.",
                       fix="Run ollama ps and check the documentation for your Ollama version.")
    return replace(check, status="PASS", evidence=evidence, cause="", fix="")


def diagnose(skip_torch: bool = False, expected_model: str | None = None, *,
             restricted: bool = False) -> Diagnosis:
    system = platform.system()
    architecture = ARCHITECTURES.get(platform.machine().lower(), "Unknown")
    interpreter = python_check()
    system_name = SYSTEMS.get(system, "Other")
    if interpreter.status == "FAIL":
        return Diagnosis(system_name, architecture, (interpreter,))
    env = {key: os.environ[key] for key in ENV_KEYS if key in os.environ}
    vendors = p.read_adapters(system)
    nvidia = p.read_nvidia(system, restricted=restricted)
    torch = p.read_torch(skip_torch, isolated=restricted)
    disk = storage_checks(system, env.get("OLLAMA_MODELS"))
    return Diagnosis(system_name, architecture, (
        interpreter, memory_check(system, p.read_memory(system)), *disk,
        adapter_check(system, vendors, nvidia, architecture), *nvidia_checks(nvidia, vendors),
        torch_check(torch, system), cuda_check(nvidia, torch),
        *ollama_checks(p.local_endpoint(env.get("OLLAMA_HOST")), bool(p.find_program("ollama", system)),
                       system, expected_model),
        environment_check(env),
    ))
