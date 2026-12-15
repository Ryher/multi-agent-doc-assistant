"""Smoke test of a running MCP server over Streamable HTTP (official MCP Python SDK client).

Lists the tools, runs one search, lists the indexed documents and calls ``/health``.

Usage::

    uv run python -m assistant.mcp_server                 # in another terminal
    uv run python scripts/mcp_smoke.py [--url http://localhost:8001/mcp]
        [--query "Ulta Beauty net sales fourth quarter fiscal 2023"] [--top-k 3] [--source FILE]

No API key needed, costs nothing. Exit code 1 if a step fails or the search finds nothing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from urllib.parse import urlsplit, urlunsplit

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test the MCP document server.")
    parser.add_argument("--url", default="http://localhost:8001/mcp", help="MCP endpoint URL")
    parser.add_argument(
        "--query", default="Ulta Beauty net sales fourth quarter fiscal 2023", help="search text"
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--source", default=None, help="restrict the search to one file")
    return parser.parse_args(argv)


def health_url(mcp_url: str) -> str:
    parts = urlsplit(mcp_url)
    return urlunsplit((parts.scheme, parts.netloc, "/health", "", ""))


def short(text: str, width: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


async def main(args: argparse.Namespace) -> int:
    async with (
        streamable_http_client(args.url) as (read, write, _),
        ClientSession(read, write) as session,
    ):
        init = await session.initialize()
        print(f"Connected to {init.serverInfo.name} (protocol {init.protocolVersion})")

        tools = (await session.list_tools()).tools
        print(f"\nTools ({len(tools)}):")
        for tool in tools:
            params = ", ".join(tool.inputSchema.get("properties", {})) or "-"
            print(f"  {tool.name}({params}): {short(tool.description or '', 100)}")

        arguments: dict[str, object] = {"query": args.query, "top_k": args.top_k}
        if args.source:
            arguments["source"] = args.source
        result = await session.call_tool("search_documents", arguments)
        if result.isError:
            print(f"\nsearch_documents failed: {result.content}", file=sys.stderr)
            return 1
        hits = (result.structuredContent or {}).get("result", [])
        print(f"\nsearch_documents({json.dumps(arguments)}): {len(hits)} hits")
        for hit in hits:
            print(
                f"  {hit['score']:.3f}  {hit['source']}, page {hit['page']}: {short(hit['text'])}"
            )

        docs = (await session.call_tool("list_documents", {})).structuredContent or {}
        print("\nlist_documents:")
        for doc in docs.get("result", []):
            print(
                f"  {doc['source']}: {doc['pages']} pages, {doc['chunks']} chunks, "
                f"indexed {doc['indexed_at']}"
            )

    async with httpx.AsyncClient() as http:
        response = await http.get(health_url(args.url), timeout=10)
    print(f"\nGET /health -> {response.status_code} {response.text}")

    return 0 if hits and response.status_code == 200 else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main(parse_args())))
