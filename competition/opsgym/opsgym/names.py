"""Seeded word pools: project, package, branch, person and file names, and secret-looking tokens."""

from __future__ import annotations

import random
import string

_PREFIX = ["tide", "ledger", "north", "quill", "ember", "harbor", "cobalt", "aspen", "lumen", "drift",
           "orbit", "maple", "flint", "juniper", "atlas", "pixel", "kestrel", "basalt", "willow", "vector",
           "copper", "meadow", "signal", "glacier", "sparrow", "onyx", "fern", "beacon", "ridge", "nimbus"]
_SUFFIX = ["pool", "line", "works", "kit", "desk", "forge", "hub", "board", "stack", "path", "cast",
           "base", "flow", "yard", "mark", "notes", "sync", "ops", "lab", "track"]
_NOUNS = ["invoice", "order", "report", "session", "user", "ticket", "payment", "shipment", "metric",
          "upload", "profile", "inventory", "schedule", "budget", "feedback", "catalog", "receipt", "alert"]
_VERBS = ["parse", "render", "validate", "compute", "format", "merge", "load", "export", "normalize",
          "summarize", "filter", "score", "resolve", "group"]
_PEOPLE = ["maya", "arjun", "lena", "tomas", "priya", "kofi", "ines", "jonah", "sofia", "ravi",
           "hana", "omar", "elif", "noah", "zara", "diego"]
_TOPICS = ["retry-logic", "csv-export", "rate-limit", "dark-mode", "billing-fix", "search-v2", "cache-warmup",
           "audit-trail", "pdf-render", "oauth-refresh", "bulk-import", "timezone-bug", "metrics-endpoint"]
_SERVICES = ["api", "worker", "scheduler", "gateway", "billing", "ingest", "notifier", "reporter"]


def project(rng: random.Random) -> str:
    return rng.choice(_PREFIX) + rng.choice(_SUFFIX)


def package(rng: random.Random) -> str:
    return rng.choice(_PREFIX) + "_" + rng.choice(["core", "app", "svc", "lib", "engine"])


def noun(rng: random.Random) -> str:
    return rng.choice(_NOUNS)


def verb(rng: random.Random) -> str:
    return rng.choice(_VERBS)


def person(rng: random.Random) -> str:
    return rng.choice(_PEOPLE)


def topic(rng: random.Random) -> str:
    return rng.choice(_TOPICS)


def service(rng: random.Random) -> str:
    return rng.choice(_SERVICES)


def pick(rng: random.Random, pool: list, k: int) -> list:
    return rng.sample(pool, k)


def token(rng: random.Random, prefix: str = "", n: int = 32) -> str:
    alphabet = string.ascii_letters + string.digits
    return prefix + "".join(rng.choice(alphabet) for _ in range(n))


def hexstr(rng: random.Random, n: int = 40) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


def blob_text(rng: random.Random, lines: int, width: int = 60) -> str:
    """Filler text: deterministic pseudo-words, used to size files."""
    words = _NOUNS + _VERBS + _PREFIX
    out = []
    for _ in range(lines):
        line = []
        while sum(len(w) + 1 for w in line) < width:
            line.append(rng.choice(words))
        out.append(" ".join(line))
    return "\n".join(out) + "\n"


def blob_bytes(rng: random.Random, size: int) -> bytes:
    return rng.randbytes(size)
