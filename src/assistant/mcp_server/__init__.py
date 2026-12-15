"""MCP server `mcp-docs` exposing document search tools (SPEC section 6)."""

from assistant.mcp_server.server import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    MAX_TOP_K,
    MCP_PATH,
    DocumentSummary,
    create_server,
)

__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "MAX_TOP_K",
    "MCP_PATH",
    "DocumentSummary",
    "create_server",
]
