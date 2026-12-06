"""Offline links to selected AI Error Atlas entries for the local AI stack."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .checks import Diagnosis

ATLAS_URL = "https://linpaws7.github.io/AI-Error-Atlas/"
PLATFORMS = ("cuda", "ollama", "pytorch")
MESSAGE_LIMIT = 512
MATCH_LIMIT = 3


@dataclass(frozen=True)
class Entry:
    id: str
    title: str
    next_check: str
    patterns: tuple[str, ...]
    require_platform: bool = False

    @property
    def platform(self) -> str:
        return self.id.split("-", 1)[0]

    def reference(self) -> dict[str, str]:
        return {
            "id": self.id, "platform": self.platform, "title": self.title,
            "next_check": self.next_check, "url": ATLAS_URL + "#" + self.id,
        }


# Entry IDs verified against Linpaws7/AI-Error-Atlas commit 9ceb19f4822db7574a6b1131df7f37beb267c260.
# Titles and match rules below are written for this integration.
ENTRIES = (
    Entry("cuda-out-of-memory", "CUDA device allocation failed",
          "Inspect free VRAM and peak allocations for the failing workload.", ("cudaerrormemoryallocation",)),
    Entry("cuda-no-device", "CUDA cannot see a device",
          "Check GPU visibility on the host and inside the workload environment.",
          ("cudaerrornodevice", "no cuda capable device is detected")),
    Entry("cuda-insufficient-driver", "CUDA driver and runtime version mismatch",
          "Compare the host driver and the installed runtime with NVIDIA's compatibility table.",
          ("cudaerrorinsufficientdriver", "cuda driver version is insufficient for cuda runtime version")),
    Entry("cuda-no-kernel-image", "CUDA kernel binary does not target the GPU",
          "Compare your GPU's compute capability with the targets included in the package.",
          ("cudaerrornokernelimagefordevice", "no kernel image is available for execution on the device")),
    Entry("cuda-device-assert", "CUDA device-side assertion",
          "Reduce the input to a small failing case and check indexing or label bounds.",
          ("cudaerrorassert", "device side assert triggered")),
    Entry("cuda-unsupported-ptx", "CUDA driver cannot compile this PTX",
          "Check which toolkit produced the PTX and whether the installed driver supports it.",
          ("cudaerrorunsupportedptxversion", "the provided ptx was compiled with an unsupported toolchain")),
    Entry("cuda-initialization-error", "CUDA failed to initialise",
          "Check if the OS and workload can see the GPU before retrying CUDA startup.",
          ("cudaerrorinitializationerror", "cuda initialization error")),
    Entry("pytorch-cuda-out-of-memory", "PyTorch CUDA memory allocation failed",
          "Check PyTorch's allocated and reserved memory, then try a smaller input or batch.",
          ("cuda out of memory", "cuda error out of memory")),
    Entry("pytorch-cpu-only-build", "PyTorch was built without CUDA",
          "Check torch.version.cuda in the interpreter that runs the workload.",
          ("torch not compiled with cuda enabled", "pytorch was compiled without cuda support")),
    Entry("pytorch-mixed-devices", "PyTorch operation mixes tensor devices",
          "Compare the device of each input tensor and the model's parameters.",
          ("expected all tensors to be on the same device",)),
    Entry("ollama-not-generative", "Ollama model does not support generation",
          "Check whether the selected model supports text generation at that endpoint.",
          ("does not support generate",), True),
    Entry("ollama-connection-refused", "Ollama connection refused",
          "Check whether the Ollama daemon is running on the configured address and port.",
          ("connection refused", "winerror 10061"), True),
    Entry("ollama-missing-model", "Ollama model is missing",
          "Compare the full model name and tag with the model list on the same daemon.",
          (r"model [a-z0-9 ]{1,120} not found",), True),
    Entry("ollama-bad-json", "Ollama rejected a request",
          "Compare the error body and your request fields with the endpoint documentation.",
          ("400 bad request",), True),
    Entry("ollama-runner-error", "Ollama reported a runner error",
          "Check the Ollama server log around the timestamp of the failing request.",
          ("500 internal server error", "llama runner process has terminated"), True),
    Entry("ollama-queue-full", "Ollama cannot accept more requests",
          "Check concurrent requests and retry with lower concurrency and backoff.",
          ("503 service unavailable",), True),
)
BY_ID = {entry.id: entry for entry in ENTRIES}


def lookup(message: str, platform: str | None = None) -> list[dict[str, str]]:
    """Match known signatures locally. The supplied message is never returned."""
    if (not isinstance(message, str) or not message.strip() or len(message) > MESSAGE_LIMIT
            or (platform is not None and platform not in PLATFORMS)):
        raise ValueError("Provide a non-empty error excerpt of at most 512 characters and an optional supported platform.")

    normalized = " ".join(re.findall(r"[a-z0-9]+", message.lower()))
    words = set(normalized.split())
    matches = []
    for entry in ENTRIES:
        if platform is not None and entry.platform != platform:
            continue
        if entry.require_platform and platform is None and entry.platform not in words:
            continue
        scores = [len(hit[0]) for pattern in entry.patterns
                  if (hit := re.search(rf"\b(?:{pattern})\b", normalized))]
        if scores:
            matches.append((max(scores), entry.id))
    matches.sort(key=lambda match: (-match[0], match[1]))
    return [BY_ID[entry_id].reference() for _, entry_id in matches[:MATCH_LIMIT]]


def related(diagnosis: Diagnosis) -> list[dict[str, str]]:
    """Return Atlas references selected by observed diagnostic conditions."""
    return [{"check": check.key, **BY_ID[check.atlas_id].reference()}
            for check in diagnosis.checks if check.atlas_id is not None]
