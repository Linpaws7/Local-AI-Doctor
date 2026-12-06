"""Bounded local observations. Keep untrusted output inside this module."""

from __future__ import annotations

import ctypes
import errno
import http.client
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

MIB = 1024 ** 2
GIB = 1024 ** 3
HTTP_LIMIT = 2 * MIB
HTTP_RESPONSE_TIMEOUT = 2.5
OLLAMA_ROUTES = frozenset({"/api/version", "/api/tags", "/api/ps"})
DEFAULT_OLLAMA_PORT = 11434
WINDOWS_REFUSED = 10061
TORCH_MARKER = "LOCAL_AI_DOCTOR_TORCH "
VERSION = re.compile(r"[0-9]{1,5}(?:\.[0-9]{1,5}){0,3}")
OLLAMA_VERSION = re.compile(
    r"[0-9]{1,5}\.[0-9]{1,5}\.[0-9]{1,5}(?:[-+][a-zA-Z0-9.-]{1,32}){0,2}"
)
PCI_VENDORS = {"0x10de": "NVIDIA", "0x1002": "AMD", "0x8086": "Intel"}
TORCH_CODE = """
import importlib.util
import json

marker = "LOCAL_AI_DOCTOR_TORCH "
if importlib.util.find_spec("torch") is None:
    print(marker + '{"state":"missing"}')
else:
    try:
        import torch
        cuda = bool(torch.cuda.is_available())
        mps = getattr(torch.backends, "mps", None)
        print(marker + json.dumps({
            "state": "ok",
            "version": str(torch.__version__),
            "cuda_build": getattr(torch.version, "cuda", None),
            "hip_build": getattr(torch.version, "hip", None),
            "cuda": cuda,
            "device_count": torch.cuda.device_count() if cuda else 0,
            "mps": bool(mps and mps.is_available()),
        }))
    except (ImportError, OSError):
        print(marker + '{"state":"import_error"}')
    except Exception:
        print(marker + '{"state":"probe_error"}')
"""


def numeric_version(value: object) -> str | None:
    return value if isinstance(value, str) and VERSION.fullmatch(value) else None


def measure_int(value: object) -> int | None:
    return value if type(value) is int and 0 <= value <= 2 ** 60 else None


def gpu_vendor(name: str) -> str:
    name = name.lower()
    if "nvidia" in name:
        return "NVIDIA"
    if any(part in name for part in ("radeon", "advanced micro devices", "amd")):
        return "AMD"
    if "intel" in name:
        return "Intel"
    if "apple" in name:
        return "Apple"
    return "Other"


@dataclass(frozen=True)
class Command:
    state: str
    stdout: str = ""
    code: int | None = None


def run(args: list[str], timeout: float = 5) -> Command:
    try:
        result = subprocess.run(
            args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, timeout=timeout, check=False,
            encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        return Command("timeout")
    except (OSError, ValueError):
        return Command("unavailable")
    return Command("ok" if result.returncode == 0 else "error", result.stdout, result.returncode)


def windows_tool(*parts: str, variable: str = "SystemRoot") -> str | None:
    root = os.environ.get(variable)
    if root:
        path = Path(root).joinpath(*parts)
        if path.is_absolute() and not path.drive.startswith(("\\\\", "//")) and path.is_file():
            return str(path)
    return None


def find_program(name: str, system: str) -> str | None:
    exe = name + ".exe" if system == "Windows" else name
    # Require absolute PATH entries. Avoid implicit current-directory search on Windows.
    entries = [entry for entry in os.get_exec_path() if os.path.isabs(entry)]
    for entry in entries:
        path = Path(entry) / exe
        if system == "Windows" and str(path).startswith(("\\\\", "//")):
            continue
        program = shutil.which(str(path))
        if program:
            return program
    candidates = []
    if system == "Windows":
        for variable, subdirectories in {
            "LOCALAPPDATA": {"ollama": ("Programs", "Ollama")},
            "ProgramFiles": {
                "ollama": ("Ollama",), "nvidia-smi": ("NVIDIA Corporation", "NVSMI"),
            },
        }.items():
            root = os.environ.get(variable)
            if root and name in subdirectories:
                candidates.append(Path(root).joinpath(*subdirectories[name], exe))
        if name == "nvidia-smi":
            system_tool = windows_tool("System32", exe)
            if system_tool:
                return system_tool
    elif system == "Linux" and name == "nvidia-smi":
        candidates.append(Path("/usr/lib/wsl/lib/nvidia-smi"))
    elif system == "Darwin" and name == "ollama":
        candidates.append(Path("/Applications/Ollama.app/Contents/Resources/ollama"))
    return next((str(path) for path in candidates if path.is_absolute() and path.is_file()), None)


@dataclass(frozen=True)
class Memory:
    total: int
    available: int | None


class WindowsMemory(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
        ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
        ("page_total", ctypes.c_uint64), ("page_available", ctypes.c_uint64),
        ("virtual_total", ctypes.c_uint64), ("virtual_available", ctypes.c_uint64),
        ("extended_available", ctypes.c_uint64),
    ]


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="ascii", errors="replace")
    except OSError:
        return ""


def linux_memory(output: str) -> Memory | None:
    values = dict(re.findall(r"^(MemTotal|MemAvailable):\s+([0-9]+)\s+kB\s*$", output, re.M))
    if "MemTotal" not in values:
        return None
    available = int(values["MemAvailable"]) * 1024 if "MemAvailable" in values else None
    return Memory(int(values["MemTotal"]) * 1024, available)


def read_memory(system: str) -> Memory | None:
    if system == "Windows":
        memory = WindowsMemory()
        memory.length = ctypes.sizeof(memory)
        try:
            function = ctypes.windll.kernel32.GlobalMemoryStatusEx
            function.argtypes = [ctypes.POINTER(WindowsMemory)]
            function.restype = ctypes.c_int
            if function(ctypes.byref(memory)):
                return Memory(memory.total, memory.available)
        except (AttributeError, OSError):
            return None
    if system == "Linux":
        return linux_memory(read_text(Path("/proc/meminfo")))
    if system == "Darwin":
        result = run(["/usr/sbin/sysctl", "-n", "hw.memsize"])
        if result.state == "ok" and result.stdout.strip().isdigit():
            return Memory(int(result.stdout.strip()), None)
    return None


def disk_free(path: Path, system: str, existing_ancestor: bool = False) -> int | None:
    try:
        # An explicit UNC path can contact a remote SMB service.
        if system == "Windows" and (str(path).startswith(("\\\\", "//")) or not path.drive):
            return None
        if existing_ancestor:
            path = next((item for item in (path, *path.parents) if item.is_dir()), path)
        return shutil.disk_usage(path).free
    except (OSError, ValueError):
        return None


def windows_adapters(output: str) -> tuple[str, ...] | None:
    try:
        names = json.loads(output)
    except ValueError:
        return None
    if isinstance(names, str):
        names = [names]
    if isinstance(names, list) and all(isinstance(name, str) for name in names):
        return tuple(gpu_vendor(name) for name in names)
    return None


def mac_adapters(output: str) -> tuple[str, ...] | None:
    try:
        displays = json.loads(output)["SPDisplaysDataType"]
        return tuple(gpu_vendor(adapter.get("sppci_model", "")) for adapter in displays)
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def read_adapters(system: str) -> tuple[str, ...] | None:
    if system == "Windows":
        ps = windows_tool("System32", "WindowsPowerShell", "v1.0", "powershell.exe")
        if not ps:
            return None
        result = run([
            ps, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command",
            '$ErrorActionPreference="Stop"; [Console]::OutputEncoding=[Text.Encoding]::UTF8; '
            '$names=@(Get-CimInstance -ClassName Win32_VideoController | '
            'ForEach-Object { [string]$_.Name }); ConvertTo-Json -InputObject $names -Compress',
        ], timeout=8)
        return windows_adapters(result.stdout) if result.state == "ok" else None
    if system == "Linux":
        pci = Path("/sys/bus/pci/devices")
        try:
            return tuple(PCI_VENDORS.get(read_text(device / "vendor").strip(), "Other")
                         for device in sorted(pci.iterdir())
                         if read_text(device / "class").startswith("0x03"))
        except OSError:
            return None
    if system == "Darwin":
        result = run(["/usr/sbin/system_profiler", "-json", "SPDisplaysDataType"], timeout=8)
        return mac_adapters(result.stdout) if result.state == "ok" else None
    return None


@dataclass(frozen=True)
class Nvidia:
    state: str
    driver: str | None = None
    cuda_ceiling: str | None = None
    # Total and currently free MiB as reported per device by NVIDIA.
    devices: tuple[tuple[int | None, int | None], ...] = ()
    code: int | None = None


def nvidia_xml(output: str) -> Nvidia:
    # Drop the external DOCTYPE declaration emitted by nvidia-smi; reject entities.
    if "<!ENTITY" in output.upper():
        return Nvidia("invalid")
    output = re.sub(r"<!DOCTYPE nvidia_smi_log SYSTEM \"[^\"]+\">", "", output, count=1)
    try:
        root = ET.fromstring(output)
    except ET.ParseError:
        return Nvidia("invalid")
    if root.tag != "nvidia_smi_log":
        return Nvidia("invalid")

    def mib(value: str | None) -> int | None:
        match = re.fullmatch(r"\s*([0-9]{1,10})\s+MiB\s*", value or "")
        return int(match[1]) if match else None

    devices = tuple(
        (mib(gpu.findtext("fb_memory_usage/total")), mib(gpu.findtext("fb_memory_usage/free")))
        for gpu in root.findall("gpu")
    )
    return Nvidia("ok", numeric_version(root.findtext("driver_version")),
                  numeric_version(root.findtext("cuda_version")), devices)


def system_nvidia_smi(system: str) -> str | None:
    """Find nvidia-smi in system locations without consulting PATH."""
    if system == "Windows":
        return (windows_tool("System32", "nvidia-smi.exe")
                or windows_tool("NVIDIA Corporation", "NVSMI", "nvidia-smi.exe", variable="ProgramFiles"))
    if system == "Linux":
        for path in (Path("/usr/bin/nvidia-smi"), Path("/usr/lib/wsl/lib/nvidia-smi")):
            if path.is_file():
                return str(path)
    return None


def read_nvidia(system: str, *, restricted: bool = False) -> Nvidia:
    program = system_nvidia_smi(system) if restricted else find_program("nvidia-smi", system)
    if not program:
        return Nvidia("missing")
    result = run([program, "-q", "-x"], timeout=8)
    if result.state != "ok":
        return Nvidia(result.state, code=result.code)
    return nvidia_xml(result.stdout)


@dataclass(frozen=True)
class Torch:
    state: str
    version: str | None = None
    cuda_build: str | None = None
    hip_build: str | None = None
    cuda: bool = False
    devices: int = 0
    mps: bool = False


def torch_result(output: str) -> Torch:
    records = [line[len(TORCH_MARKER):] for line in output.splitlines()
               if line.startswith(TORCH_MARKER)]
    if len(records) != 1:
        return Torch("invalid")
    try:
        data = json.loads(records[0])
        state = data["state"]
        if state in ("missing", "import_error", "probe_error"):
            return Torch(state)
        if state != "ok" or type(data["cuda"]) is not bool or type(data["mps"]) is not bool:
            return Torch("invalid")
        version = data.get("version")
        # Drop local wheel/build suffixes and anything that is not a release number.
        version = numeric_version(version.partition("+")[0]) if isinstance(version, str) else None
        return Torch("ok", version, numeric_version(data.get("cuda_build")),
                     numeric_version(data.get("hip_build")), data["cuda"],
                     measure_int(data.get("device_count")) or 0, data["mps"])
    except (ValueError, TypeError, KeyError):
        return Torch("invalid")


def read_torch(skip: bool, *, isolated: bool = False) -> Torch:
    if skip:
        return Torch("skipped")
    result = run([sys.executable, "-B", "-I" if isolated else "-P", "-c", TORCH_CODE], timeout=30)
    torch = torch_result(result.stdout) if result.state == "ok" else Torch(result.state)
    return Torch("isolated_missing") if isolated and torch.state == "missing" else torch


@dataclass(frozen=True)
class Endpoint:
    state: str
    host: str = ""
    port: int = DEFAULT_OLLAMA_PORT


def local_endpoint(config: str | None) -> Endpoint:
    value = (config or "").strip() or "127.0.0.1"
    if len(value) > 300 or any(char.isspace() for char in value):
        return Endpoint("invalid")
    if value in {"::", "::1"}:
        value = f"[{value}]"
    try:
        parsed = urlsplit(value if "://" in value else f"http://{value}")
        port = parsed.port if parsed.port is not None else DEFAULT_OLLAMA_PORT
        host = parsed.hostname
    except ValueError:
        return Endpoint("invalid")
    if (not host or parsed.username is not None or parsed.password is not None
            or parsed.path not in {"", "/"} or parsed.query or parsed.fragment
            or not 1 <= port <= 65535 or parsed.scheme not in {"http", "https"}
            or any(char in value for char in "?#%\\") or parsed.netloc.endswith(":")):
        return Endpoint("invalid")
    if "[" in parsed.netloc and not re.fullmatch(r"\[[^\]]+\](?::[0-9]+)?", parsed.netloc):
        return Endpoint("invalid")
    if parsed.scheme != "http":
        return Endpoint("unsupported")
    if host == "localhost":
        # Try IPv4 first, with IPv6 fallback only when connection is refused.
        return Endpoint("ok", "localhost", port)
    if host in {"0.0.0.0", "::"}:
        return Endpoint("ok", "127.0.0.1" if host == "0.0.0.0" else "::1", port)
    try:
        address = ipaddress.ip_address(host)
        if address.is_loopback:
            return Endpoint("ok", str(address), port)
    except ValueError:
        pass
    return Endpoint("remote")


@dataclass(frozen=True)
class Response:
    state: str
    data: dict | None = None
    status: int | None = None
    connected: bool = False


def request(host: str, port: int, route: str) -> Response:
    # Validate at the I/O boundary as well as when interpreting OLLAMA_HOST.
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback or route not in OLLAMA_ROUTES or type(port) is not int or not 1 <= port <= 65535:
        return Response("invalid")
    connection = http.client.HTTPConnection(host, port, timeout=1.5)
    connected = False
    watchdog = None
    deadline_reached = threading.Event()

    def stop_response(sock: socket.socket) -> None:
        deadline_reached.set()
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    try:
        connection.connect()
        connected = True
        # Socket timeouts limit inactivity. A watchdog also bounds a slowly streamed response.
        watchdog = threading.Timer(HTTP_RESPONSE_TIMEOUT, stop_response, (connection.sock,))
        watchdog.daemon = True
        watchdog.start()
        connection.request("GET", route, headers={"Accept": "application/json"})
        with connection.getresponse() as response:
            if response.status != 200:
                return Response("http_error", status=response.status, connected=True)
            body = response.read(HTTP_LIMIT + 1)
            if deadline_reached.is_set():
                return Response("timeout", connected=True)
            if len(body) > HTTP_LIMIT:
                return Response("oversize", connected=True)
        data = json.loads(body)
        if isinstance(data, dict):
            return Response("ok", data, connected=True)
        return Response("invalid", connected=True)
    except TimeoutError:
        return Response("timeout", connected=connected)
    except OSError as error:
        if deadline_reached.is_set():
            return Response("timeout", connected=connected)
        if error.errno in {errno.ECONNREFUSED, WINDOWS_REFUSED} and not connected:
            return Response("refused")
        return Response("io_error", connected=connected)
    except (ValueError, RecursionError, http.client.HTTPException):
        return Response("timeout" if deadline_reached.is_set() else "invalid", connected=connected)
    finally:
        if watchdog is not None:
            watchdog.cancel()
        connection.close()
