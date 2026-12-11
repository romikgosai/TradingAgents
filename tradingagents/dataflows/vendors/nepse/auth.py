"""Session credentials for the NEPSE JSON API (nepalstock.com.np).

The exchange publishes no API, but its own web client bootstraps a session with
``GET /api/authenticate/prove``. That call returns an encrypted ``accessToken``
plus five integer ``salts``. Before the token is accepted it loses five
characters - one at each of five offsets - and is then sent as
``Authorization: Salter <token>``.

The site derives the offsets with a small obfuscated WebAssembly module. The
derivation is reproduced here in plain Python: every one of the module's five
functions reads only the *second* salt, splits its last three decimal digits,
and looks up a constant indexed by their sum. Keeping this here means the
client needs nothing but ``httpx`` at runtime.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

PROVE_PATH = "/api/authenticate/prove"

# Constant table embedded in the site's wasm helper (data segment at offset
# 1024, 39 x int32). Indexed by the sum of the salt's last three digits.
_OFFSET_TABLE = (
    5, 8, 4, 7, 9, 4, 6, 9, 5, 5, 6, 5, 3, 5, 4, 4, 9, 6,
    6, 8, 8, 6, 8, 6, 5, 8, 4, 9, 5, 9, 8, 5, 3, 4, 7, 7,
    4, 7, 3,
)


@dataclass(frozen=True)
class Credentials:
    """A ready-to-use session token and the salts that produced it."""

    token: str
    salts: tuple[int, ...]
    issued_at: float

    def age(self) -> float:
        return time.monotonic() - self.issued_at


def cut_points(second_salt: int) -> tuple[int, int, int, int, int]:
    """The five character positions the site strips from a raw token."""
    hundreds = (second_salt // 100) % 10
    tens = (second_salt // 10) % 10
    ones = second_salt % 10
    base = _OFFSET_TABLE[hundreds + tens + ones]
    return (
        base + 22,
        base + hundreds + tens + 32,
        base + hundreds + tens + 60,
        base + tens + 88,
        base + hundreds + 110,
    )


def unsalt(token: str, second_salt: int) -> str:
    """Strip the five decoy characters from ``token``.

    Raises ``ValueError`` if the offsets no longer fit the token, which is the
    signal that the exchange changed its token format.
    """
    first, second, third, fourth, fifth = cut_points(second_salt)
    if fifth >= len(token):
        raise ValueError(
            "NEPSE token is shorter than its expected cut points "
            f"({len(token)} chars, last cut at {fifth}); the exchange likely changed its format"
        )
    return (
        token[:first]
        + token[first + 1 : second]
        + token[second + 1 : third]
        + token[third + 1 : fourth]
        + token[fourth + 1 : fifth]
        + token[fifth + 1 :]
    )


def credentials_from_prove(payload: dict) -> Credentials:
    """Build ``Credentials`` from a ``/api/authenticate/prove`` response.

    The access token is unsalted with ``salt2``; the refresh token (unused -
    the client simply re-proves, tokens live ~45 seconds) would use ``salt1``.
    """
    salts = tuple(int(payload[f"salt{i}"]) for i in range(1, 6))
    token = unsalt(str(payload["accessToken"]), salts[1])
    return Credentials(token=token, salts=salts, issued_at=time.monotonic())


def authorization_header(credentials: Credentials) -> dict[str, str]:
    return {"Authorization": f"Salter {credentials.token}"}
