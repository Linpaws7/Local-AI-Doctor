"""Command-line interface and safe report formats."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .checks import Diagnosis, diagnose

STATUSES = ("PASS", "WARNING", "FAIL", "UNKNOWN")


def summary(diagnosis: Diagnosis) -> str:
    counts = Counter(check.status for check in diagnosis.checks)
    return "  |  ".join(f"{counts[status]} {status}" for status in STATUSES)


def text_report(diagnosis: Diagnosis, verbose: bool = False) -> str:
    lines = [f"Local AI Doctor {__version__}  |  {diagnosis.system} / {diagnosis.architecture}", ""]
    for check in diagnosis.checks:
        lines.append(f"{check.status:<7}  {check.name:<22}  {check.evidence}")
    lines += ["", summary(diagnosis)]
    attention = [check for status in ("FAIL", "WARNING", "UNKNOWN") for check in diagnosis.checks
                 if check.status == status and (status != "UNKNOWN" or verbose)]
    if attention:
        lines += ["", "What to check next"]
        for check in attention:
            lines += [
                f"  {check.name}", f"    Cause: {check.cause}",
                f"    Try:   {check.fix}", f"    Docs:  {check.docs}",
            ]
    return "\n".join(lines)


def markdown_report(diagnosis: Diagnosis) -> str:
    # All rendered text comes from allowlisted values and controlled templates in checks.py.
    lines = [
        "# Local AI Doctor diagnostic report", "",
        f"- Doctor version: {__version__}",
        f"- Platform: {diagnosis.system} / {diagnosis.architecture}",
        f"- Summary: {summary(diagnosis).replace('  |  ', ', ')}", "",
        "| Status | Check | Observation |", "| --- | --- | --- |",
    ]
    for check in diagnosis.checks:
        lines.append(f"| {check.status} | {check.name} | {check.evidence} |")
    lines += ["", "## Checks", ""]
    for check in diagnosis.checks:
        lines.append(f"**{check.name}** ([Official documentation]({check.docs}))")
        if check.cause:
            lines += ["", f"- Probable cause: {check.cause}", f"- Recommended action: {check.fix}"]
        lines.append("")
    return "\n".join(lines)


def json_report(diagnosis: Diagnosis) -> str:
    return json.dumps({"schema_version": 1, "doctor_version": __version__, **asdict(diagnosis)}, indent=2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="local-ai-doctor",
                                     description="Diagnose the hardware, Python and Ollama stack for local AI.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--report", type=Path, metavar="FILE",
                        help="write a shareable Markdown report to a new file")
    parser.add_argument("--format", choices=("text", "json"), default="text",
                        help="set the stdout format (default: text)")
    parser.add_argument("--verbose", action="store_true", help="show UNKNOWN guidance in text output")
    parser.add_argument("--model", metavar="NAME[:TAG]",
                        help="check whether a specific model is installed without printing its name")
    parser.add_argument("--skip-torch", action="store_true", help="skip the PyTorch subprocess import")
    parser.add_argument("--strict", action="store_true", help="return exit code 1 when any check is FAIL")
    args = parser.parse_args(argv)
    if args.model is not None and not args.model.strip():
        parser.error("--model requires a non-empty model reference")
    result = diagnose(skip_torch=args.skip_torch, expected_model=args.model.strip() if args.model else None)
    if args.report:
        try:
            with args.report.open("x", encoding="utf-8", newline="\n") as output:
                output.write(markdown_report(result))
        except FileExistsError:
            print("Report file already exists. Specify a new filename.", file=sys.stderr)
            return 2
        except (OSError, ValueError):
            print("Report file could not be written. Check destination permissions and free space.", file=sys.stderr)
            return 2
        if args.format == "text":
            print("Sanitised Markdown report saved.", file=sys.stderr)
    print(json_report(result) if args.format == "json" else text_report(result, args.verbose))
    return int(args.strict and any(check.status == "FAIL" for check in result.checks))
