"""`X-API-Key` check for all `/api/*` routes (SPEC section 7.1)."""

import logging
import secrets

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

logger = logging.getLogger(__name__)

API_KEY_HEADER = "X-API-Key"

MISSING_SERVER_KEY = (
    "Auf dem Server ist kein API-Key konfiguriert (Umgebungsvariable API_KEY). "
    "Bis dahin sind die /api-Routen gesperrt."
)
INVALID_KEY = "Ungültiger oder fehlender API-Key (Header X-API-Key)."

_api_key_header = APIKeyHeader(
    name=API_KEY_HEADER,
    auto_error=False,
    description="Shared API key (environment variable API_KEY on the server).",
)


async def require_api_key(
    request: Request, provided: str | None = Security(_api_key_header)
) -> None:
    """Reject the request unless `X-API-Key` matches `settings.api_key`.

    Without a configured key the API is closed (503) instead of silently open: a forgotten
    `API_KEY` must not expose the assistant (and the Anthropic budget) to everyone.
    """
    expected = request.app.state.services.settings.api_key
    if expected is None:
        logger.error("Rejected %s: API_KEY is not configured", request.url.path)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, MISSING_SERVER_KEY)
    # Compare bytes in constant time (compare_digest on str only accepts ASCII).
    if provided is None or not secrets.compare_digest(
        provided.encode("utf-8"), expected.get_secret_value().encode("utf-8")
    ):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            INVALID_KEY,
            headers={"WWW-Authenticate": API_KEY_HEADER},
        )
