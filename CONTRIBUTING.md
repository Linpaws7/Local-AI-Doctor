# Contributing to Local AI Doctor

Useful contributions include false-positive fixes, native Windows reports, and small changes that improve the next troubleshooting step.

## Reporting an issue

1. Run `python -m local_ai_doctor --report doctor-report.md` with the Python environment involved.
2. Review the report before posting it. Leave private paths, credentials, raw logs and custom model names out of public issues.
3. Describe what you expected, what you observed and whether you were on the host, in WSL, or in a container. Tell us which check was misleading and whether the result can be reproduced.

## Changing a probe

- Put OS and runtime I/O in `local_ai_doctor/probes.py` and interpret its results in `local_ai_doctor/checks.py`.
- Prefer a documented OS or runtime interface. Explain uncertainty with `UNKNOWN`; reserve `FAIL` for a directly observed failure.
- Use fixed arguments, bounded local requests and structured results. Keep raw command output or API values out of the results. Preserve standard-library-only operation and normal user privileges.
- Include an official link and a specific next step. Keep checks focused on the Python, GPU, storage, and Ollama path.
- Add deterministic fixtures for new failure cases and verify that injected paths, credentials and identifiers stay out of all report formats.

## Testing changes

```bash
python -m unittest discover -v
python -m local_ai_doctor --help
python -m local_ai_doctor --skip-torch --format json
```

List the OS, Python version and checks you ran in the pull request. Label simulated data and hardware-backed runs explicitly. If you change a platform probe, include native results when available.

After installing `.[mcp]`, run `python -m unittest tests.test_mcp -v` for the local protocol tests. For Atlas changes, check each referenced ID against the upstream catalog, and add a fixture for an ambiguous or invalid excerpt. Keep the MCP input schemas closed and avoid including caller arguments in returned errors. [MCP and Atlas scope](docs/MCP.md)
