"""Optional read-only MCP server. The installed transport is local stdio."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import logging
import sys
from threading import Lock

from . import __version__, atlas
from .checks import diagnose
from .cli import report_data


def create_server(*, skip_torch: bool = False):
    from mcp import types
    from mcp.server.lowlevel import Server

    server = Server("local-ai-doctor", version=__version__, instructions=(
        "Use diagnostics as local observations. Related Atlas entries are leads. "
        "This server returns only sanitised observations and fixed reference links."
    ))
    diagnostic_lock = Lock()
    annotations = types.ToolAnnotations(readOnlyHint=True, destructiveHint=False,
                                        idempotentHint=True, openWorldHint=False)

    @server.list_tools()
    async def list_tools():
        return [
            types.Tool(
                name="diagnose_local_ai",
                description="Read sanitised observations about local Python, hardware, PyTorch and Ollama.",
                inputSchema={"type": "object", "properties": {}, "additionalProperties": False},
                annotations=annotations,
            ),
            types.Tool(
                name="lookup_atlas_error",
                description="Find related Ollama, PyTorch or CUDA entries in a small offline AI Error Atlas index.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "message": {"type": "string", "minLength": 1, "maxLength": atlas.MESSAGE_LIMIT},
                        "platform": {"type": "string", "enum": list(atlas.PLATFORMS)},
                    },
                    "required": ["message"],
                    "additionalProperties": False,
                },
                annotations=annotations,
            ),
        ]

    def error(message: str):
        return types.CallToolResult(isError=True, content=[types.TextContent(type="text", text=message)])

    def scan():
        # Acquire inside the worker. A cancelled client request cannot release a live scan.
        if not diagnostic_lock.acquire(blocking=False):
            return error("A diagnosis is already running. Try again when it finishes.")
        try:
            return report_data(diagnose(skip_torch=skip_torch, restricted=True), include_atlas=True)
        except Exception:
            return error("The local diagnosis could not complete. Run the CLI to investigate.")
        finally:
            diagnostic_lock.release()

    # Validate directly so the SDK never includes data from invalid tool arguments in its error text.
    @server.call_tool(validate_input=False)
    async def call_tool(name, arguments):
        if name == "diagnose_local_ai":
            if arguments:
                return error("The diagnostic tool takes no arguments.")
            return await asyncio.to_thread(scan)
        if name == "lookup_atlas_error":
            if arguments.keys() - {"message", "platform"}:
                return error("The Atlas tool accepts only message and optional platform.")
            if "platform" in arguments and arguments["platform"] not in atlas.PLATFORMS:
                return error("Select cuda, ollama, or pytorch as the platform.")
            try:
                return {"matches": atlas.lookup(arguments.get("message"), arguments.get("platform"))}
            except ValueError as invalid:
                return error(str(invalid))
        return error("Unknown tool.")

    return server


async def serve(*, skip_torch: bool) -> None:
    from mcp.server.stdio import stdio_server

    server = create_server(skip_torch=skip_torch)
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="local-ai-doctor-mcp", description="Run the local stdio MCP server.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--skip-torch", action="store_true", help="skip importing PyTorch during diagnosis")
    args = parser.parse_args(argv)
    if importlib.util.find_spec("mcp") is None:
        print('MCP support is optional. From the project folder, run: python -m pip install ".[mcp]"',
              file=sys.stderr)
        return 2
    # SDK warnings for invalid tool names must not record caller-supplied strings.
    logging.getLogger("mcp.server.lowlevel.server").setLevel(logging.ERROR)
    asyncio.run(serve(skip_torch=args.skip_torch))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
