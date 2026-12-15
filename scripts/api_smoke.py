"""Smoke test for the running API: ask questions over SSE and print the event stream (abbreviated).

Reads the API key from Settings (environment / .env), so it never has to be typed or printed.
Runs locally (`uv run python scripts/api_smoke.py ...`) or inside the api container:
    docker compose exec -T api python - --thread demo "Question?" < scripts/api_smoke.py
"""

import argparse
import json
import sys
import time

import httpx

from assistant.config import get_settings


def ask(client: httpx.Client, base: str, key: str, thread: str, question: str) -> None:
    start = time.monotonic()
    first_token: float | None = None
    answer: list[str] = []
    print(f"\n>>> {question}")
    with client.stream(
        "POST",
        f"{base}/api/chat",
        headers={"X-API-Key": key},
        json={"thread_id": thread, "message": question},
        timeout=300,
    ) as response:
        response.raise_for_status()
        event = None
        for line in response.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and event:
                data = json.loads(line.split(":", 1)[1])
                elapsed = time.monotonic() - start
                if event == "token":
                    first_token = first_token or elapsed
                    answer.append(data["text"])
                elif event == "retry":
                    print(f"[{elapsed:5.1f}s] retry: {data.get('reason', '')[:120]}")
                    answer.clear()
                elif event == "status":
                    print(f"[{elapsed:5.1f}s] status: {data.get('message')}")
                elif event == "sources":
                    pages = ", ".join(f"[{s['n']}] {s['source']} S.{s['page']}" for s in data[:6])
                    print(f"[{elapsed:5.1f}s] sources: {pages}")
                elif event == "done":
                    print(f"[{elapsed:5.1f}s] done: grounded={data.get('grounded')}")
                elif event == "error":
                    print(f"[{elapsed:5.1f}s] ERROR: {data.get('message')}")
    if first_token is not None:
        print(f"first token after {first_token:.1f}s")
    print("--- answer ---\n" + "".join(answer).strip())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("questions", nargs="+", help="One or more questions, asked in order.")
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--thread", default=f"smoke-{int(time.time())}")
    parser.add_argument(
        "--history", action="store_true", help="Print the thread history at the end."
    )
    args = parser.parse_args()

    settings = get_settings()
    if settings.api_key is None:
        print("API_KEY is not configured.", file=sys.stderr)
        return 2
    key = settings.api_key.get_secret_value()

    with httpx.Client() as client:
        for question in args.questions:
            ask(client, args.base, key, args.thread, question)
        if args.history:
            history = client.get(
                f"{args.base}/api/threads/{args.thread}", headers={"X-API-Key": key}
            ).json()
            print(f"\nhistory of {args.thread}:")
            for m in history["messages"]:
                extra = (
                    f" ({len(m.get('sources', []))} sources)" if m["role"] == "assistant" else ""
                )
                print(f"  {m['role']}: {m['content'][:80]!r}{extra}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
