"""PreToolUse hook: keep Claude away from the real .env file (it holds API keys).

Blocks shell commands that mention `.env` (but allows `.env.example`).
File tools (Read/Edit/Write) are covered by deny rules in settings.json.
Exit code 2 blocks the tool call and shows the message to Claude.
"""

import json
import re
import sys

ENV_FILE = re.compile(r"(?<![\w.])\.env(?![\w.])")


def main() -> int:
    payload = json.load(sys.stdin)
    command = (payload.get("tool_input") or {}).get("command") or ""
    if ENV_FILE.search(command):
        print(
            "Blocked: commands touching .env are not allowed (it contains secrets). "
            "Use .env.example or assistant.config.Settings instead.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
