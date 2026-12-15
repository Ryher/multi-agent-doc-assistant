"""PostToolUse hook: format and lint a Python file after Claude edits it.

Runs `uv run ruff format` and `uv run ruff check --fix` on the edited .py file.
Remaining lint errors are passed back to Claude as context so they get fixed.
Does nothing if the file is not .py or if uv / the project is not set up yet.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def find_uv() -> str | None:
    """uv on PATH, else the winget install location (PATH may be stale until restart)."""
    found = shutil.which("uv")
    if found:
        return found
    packages = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    candidates = sorted(packages.glob("astral-sh.uv_*/uv.exe")) if packages.is_dir() else []
    return str(candidates[0]) if candidates else None


def main() -> int:
    payload = json.load(sys.stdin)
    tool_input = payload.get("tool_input") or {}
    tool_response = payload.get("tool_response") or {}
    file_path = tool_input.get("file_path") or tool_response.get("filePath")
    if not file_path or Path(file_path).suffix != ".py" or not Path(file_path).exists():
        return 0

    uv = find_uv()
    project_dir = Path(payload.get("cwd") or ".")
    if uv is None or not (project_dir / "pyproject.toml").exists():
        return 0

    run = {"cwd": project_dir, "capture_output": True, "text": True}
    subprocess.run([uv, "run", "ruff", "format", file_path], **run)
    check = subprocess.run([uv, "run", "ruff", "check", "--fix", file_path], **run)

    if check.returncode != 0:
        output = {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": f"ruff found issues it could not auto-fix in {file_path}:\n"
                + check.stdout[-3000:],
            }
        }
        print(json.dumps(output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
