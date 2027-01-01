"""Temporary, isolated replay state for public-demo browser sessions."""

from __future__ import annotations

from collections import OrderedDict
import json
import re
import secrets
from threading import RLock
from time import monotonic
from typing import Any

import streamlit as st

_TOKEN_KEY = "qs_session"
_TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9_-]{40,64}$")
_MAX_SESSIONS = 32
_SESSION_TTL_SECONDS = 60 * 60 * 6
_SESSIONS: OrderedDict[str, tuple[float, Any]] = OrderedDict()
_LOCK = RLock()


def ensure_public_session_token() -> str:
    """Keep a random browser-session key in the URL so refresh can restore state."""
    token = st.query_params.get(_TOKEN_KEY)
    if not isinstance(token, str) or not _TOKEN_PATTERN.fullmatch(token):
        existing = st.session_state.get("_qs_public_session_token")
        token = (existing if isinstance(existing, str) and _TOKEN_PATTERN.fullmatch(existing)
                 else secrets.token_urlsafe(32))
        st.query_params[_TOKEN_KEY] = token
        encoded_token = json.dumps(token)
        st.html(f"""<script>
const sessionToken = {encoded_token};
const sessionUrl = new URL(window.location.href);
if (sessionUrl.searchParams.get('qs_session') !== sessionToken) {{
  sessionUrl.searchParams.set('qs_session', sessionToken);
  window.history.replaceState(window.history.state, '', sessionUrl);
}}
</script>""", unsafe_allow_javascript=True)
    return token


def current_public_session_token() -> str | None:
    """Return the valid public-session key for the current Streamlit run."""
    token = st.query_params.get(_TOKEN_KEY)
    return token if isinstance(token, str) and _TOKEN_PATTERN.fullmatch(token) else None


def _prune(now: float) -> None:
    expired = [key for key, (seen, _) in _SESSIONS.items()
               if now - seen > _SESSION_TTL_SECONDS]
    for key in expired:
        _SESSIONS.pop(key, None)
    while len(_SESSIONS) > _MAX_SESSIONS:
        _SESSIONS.popitem(last=False)


def load_public_replay(token: str) -> Any | None:
    """Restore one in-memory replay without sharing it with fresh browser sessions."""
    now = monotonic()
    with _LOCK:
        _prune(now)
        entry = _SESSIONS.get(token)
        if entry is None:
            return None
        _SESSIONS[token] = (now, entry[1])
        _SESSIONS.move_to_end(token)
        return entry[1]


def save_public_replay(token: str | None, engine: Any) -> None:
    """Keep the active replay in short-lived process memory, never on disk."""
    if token is None:
        return
    now = monotonic()
    with _LOCK:
        _SESSIONS[token] = (now, engine)
        _SESSIONS.move_to_end(token)
        _prune(now)
