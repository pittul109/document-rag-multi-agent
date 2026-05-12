"""McKesson MuleSoft auth + endpoint config.

Provides:
- `get_bearer_token()` — OAuth2 client_credentials against Okta, cached in-process.
- Module constants for the non-prod shared-standard MuleSoft endpoints and deployment names.

Importing this module also injects the OS trust store into Python's ssl module so that
McKesson's private root CA (trusted by macOS Keychain / Windows / corp Linux) is honoured
without manually configuring `REQUESTS_CA_BUNDLE` or `SSL_CERT_FILE`.
"""

from __future__ import annotations

import os
import threading
import time

import truststore

# Trust the OS certificate store before any TLS connections are made. This is required
# because McKesson's MuleSoft endpoints use a private root CA that is not in certifi.
truststore.inject_into_ssl()

import requests  # noqa: E402  (imported after truststore injection by design)


# ---------------------------------------------------------------------------
# Endpoints + deployments (non-prod shared-standard, per the SharePoint page)
# ---------------------------------------------------------------------------

OKTA_TOKEN_URL = os.getenv(
    "MCK_OKTA_TOKEN_URL",
    "https://mckauthz.oktapreview.com/oauth2/aus3kxi9kfYjXG5Vh1d7/v1/token",
)
MCK_CLIENT_ID = os.environ["MCK_CLIENT_ID"]
MCK_CLIENT_SECRET = os.environ["MCK_CLIENT_SECRET"]
MCK_SCOPE = os.getenv("MCK_SCOPE", "Mulescope")

AZURE_BASE_URL = os.getenv(
    "MCK_AZURE_BASE_URL",
    "https://api-tst.nonprod.az.mckesson.com/common/mcktech/az-openai-proxy-standard",
)
ANTHROPIC_BASE_URL = os.getenv("MCK_ANTHROPIC_BASE_URL", f"{AZURE_BASE_URL}/anthropic")

AZURE_API_VERSION = os.getenv("MCK_AZURE_API_VERSION", "2024-10-21")

CHAT_DEPLOYMENT = os.getenv("MCK_CHAT_DEPLOYMENT", "mckopenai-gpt-41-2025-04-14")
EMBEDDING_DEPLOYMENT = os.getenv(
    "MCK_EMBEDDING_DEPLOYMENT", "mckopenai-text-embedding-3-small"
)
CLAUDE_MODEL = os.getenv(
    "MCK_CLAUDE_MODEL", "mt-genai-claude-opus-4-5-20251101-preview"
)


# ---------------------------------------------------------------------------
# Bearer token cache
# ---------------------------------------------------------------------------

_REFRESH_LEEWAY_SECONDS = 60

_lock = threading.Lock()
_token: str | None = None
_expiry: float = 0.0


def get_bearer_token(force_refresh: bool = False) -> str:
    """Return a valid OAuth2 Bearer token, refreshing if needed.

    The token is cached in-process and reused until it nears expiry.
    """
    global _token, _expiry
    with _lock:
        if not force_refresh and _token and time.time() < _expiry - _REFRESH_LEEWAY_SECONDS:
            return _token
        resp = requests.post(
            OKTA_TOKEN_URL,
            data={
                "grant_type": "client_credentials",
                "client_id": MCK_CLIENT_ID,
                "client_secret": MCK_CLIENT_SECRET,
                "scope": MCK_SCOPE,
            },
            timeout=30,
        )
        resp.raise_for_status()
        body = resp.json()
        _token = body["access_token"]
        _expiry = time.time() + int(body.get("expires_in", 3600))
        return _token
