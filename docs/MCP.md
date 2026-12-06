# Optional MCP setup

The CLI runs on Python 3.11+ with the standard library. MCP support uses the official Python SDK and installs separately.

1. Open a terminal in the extracted repository. Activate your workload's virtual environment, or create one with `python -m venv .venv`.
2. Install the extra with `python -m pip install ".[mcp]"` from that environment. Run `local-ai-doctor-mcp --version` to verify the entry point.
3. In a client that supports local stdio MCP, configure the absolute path to the environment's Python. Use `.venv/Scripts/python.exe` on Windows and `.venv/bin/python` on Linux or macOS. Restart or reload your client after saving its configuration. [Official local MCP client setup](https://modelcontextprotocol.io/docs/develop/connect-local-servers)

Example for a client that uses an `mcpServers` object. Replace the illustrated path with your environment's path.

```json
{
  "mcpServers": {
    "local-ai-doctor": {
      "command": "C:/path/to/local-ai-doctor/.venv/Scripts/python.exe",
      "args": ["-I", "-B", "-m", "local_ai_doctor.mcp_server"]
    }
  }
}
```

Append `"--skip-torch"` to the launch arguments to skip importing PyTorch. The PyTorch probe uses Python's isolated mode, which ignores user-site packages and `PYTHONPATH`. Use the CLI in your usual workload environment if your PyTorch installation relies on either. The server checks NVIDIA in standard system locations.

| Tool | Arguments | Result |
| --- | --- | --- |
| `diagnose_local_ai` | None | Sanitised report JSON with findings and related Atlas links. |
| `lookup_atlas_error` | `message` of up to 512 characters and optional `platform` of `ollama`, `pytorch`, or `cuda` | Up to three matching Atlas references with a first check for each. |

Try asking your client to run Local AI Doctor and explain any Ollama or CUDA warnings. For a known exception, give it a short sanitised excerpt such as `Torch not compiled with CUDA enabled`. If you need to share the results with a client without local stdio, run `python -m local_ai_doctor --atlas --format json` and share the reviewed JSON.

## Boundaries

The MCP process communicates through stdio and starts no HTTP server. A tool call cannot supply a shell command, executable, file path, URL, or port. Doctor's HTTP probes use three fixed Ollama GET endpoints on a configured loopback listener, with time and response-size limits. The tools do not write reports, start services, run inference, or download models. They return fixed reference URLs without fetching them. The diagnostic tool runs fixed operating-system and runtime probes with normal user privileges.

Reports include observed software versions, memory and disk measurements, the local port number, and the names of selected environment variables. They omit raw output and values, private names, paths, and identifiers. Atlas lookup does not echo the supplied excerpt. An MCP client can see the tool inputs and results. Your client's own sharing and approval settings apply.

## Atlas scope

Local matching covers 16 selected CUDA, PyTorch, and Ollama entries. Titles, first checks, and match rules are maintained here. Entry IDs were verified against the [pinned upstream catalog](https://github.com/Linpaws7/AI-Error-Atlas/blob/9ceb19f4822db7574a6b1131df7f37beb267c260/site/data/errors.js) and the deployed catalog. Generic Ollama HTTP and connection errors require Ollama context to match. Open an Atlas link for the full entry, confirmation steps, and upstream sources. A linked entry is a lead to investigate.
