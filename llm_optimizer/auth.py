"""Role-based bearer/API-key authentication using SHA-256 token hashes.

Plaintext tokens are never stored in memory or logged; secrets are read from
environment variables and hashed immediately on load.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import os
from typing import Iterable, Mapping

ROLE_SUBMITTER = "submitter"
ROLE_REVIEWER = "reviewer"


def hash_token(token: str) -> str:
    """Return the lowercase hex SHA-256 digest of a token."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def is_loopback_host(host: str) -> bool:
    """Return True if host refers strictly to a loopback address."""
    cleaned = host.strip().lower()
    if cleaned in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _split_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


class AuthConfig:
    """Immutable hashed-token store for submitter and reviewer roles."""

    def __init__(
        self,
        *,
        submitter_hashes: Iterable[str] = (),
        reviewer_hashes: Iterable[str] = (),
    ) -> None:
        self._submitter_hashes: frozenset[str] = frozenset(h.strip().lower() for h in submitter_hashes if h.strip())
        self._reviewer_hashes: frozenset[str] = frozenset(h.strip().lower() for h in reviewer_hashes if h.strip())

    @classmethod
    def from_tokens(
        cls,
        *,
        submitter_tokens: Iterable[str] = (),
        reviewer_tokens: Iterable[str] = (),
    ) -> AuthConfig:
        return cls(
            submitter_hashes=(hash_token(t) for t in submitter_tokens if t and t.strip()),
            reviewer_hashes=(hash_token(t) for t in reviewer_tokens if t and t.strip()),
        )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> AuthConfig:
        source = os.environ if env is None else env
        sub_hashes = [hash_token(t) for t in _split_csv(source.get("LLM_OPT_SUBMITTER_TOKENS"))]
        sub_hashes.extend(_split_csv(source.get("LLM_OPT_SUBMITTER_TOKEN_HASHES")))
        rev_hashes = [hash_token(t) for t in _split_csv(source.get("LLM_OPT_REVIEWER_TOKENS"))]
        rev_hashes.extend(_split_csv(source.get("LLM_OPT_REVIEWER_TOKEN_HASHES")))
        return cls(submitter_hashes=sub_hashes, reviewer_hashes=rev_hashes)

    @property
    def enabled(self) -> bool:
        return bool(self._submitter_hashes or self._reviewer_hashes)

    @property
    def submitter_hashes(self) -> frozenset[str]:
        return self._submitter_hashes

    @property
    def reviewer_hashes(self) -> frozenset[str]:
        return self._reviewer_hashes

    @staticmethod
    def extract_token(headers: Mapping[str, str]) -> str | None:
        """Extract a token from Authorization: Bearer <token> or X-API-Key: <token>."""
        auth_header = headers.get("Authorization")
        if auth_header:
            parts = auth_header.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
                return parts[1].strip()
        api_key = headers.get("X-API-Key")
        if api_key and api_key.strip():
            return api_key.strip()
        return None

    def authenticate(self, token: str | None) -> frozenset[str] | None:
        """Verify token in constant time and return granted roles, or None if invalid."""
        if not token:
            return None
        digest = hash_token(token)
        roles: set[str] = set()
        for h in self._submitter_hashes:
            if hmac.compare_digest(digest, h):
                roles.add(ROLE_SUBMITTER)
        for h in self._reviewer_hashes:
            if hmac.compare_digest(digest, h):
                roles.add(ROLE_REVIEWER)
        return frozenset(roles) if roles else None

    def __repr__(self) -> str:
        return (
            f"AuthConfig(enabled={self.enabled}, "
            f"submitter_count={len(self._submitter_hashes)}, "
            f"reviewer_count={len(self._reviewer_hashes)})"
        )
