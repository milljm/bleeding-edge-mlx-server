"""Model-name normalization and matching rules shared by the pool and progress."""

from __future__ import annotations


def normalize_name(name: str) -> str:
    """Canonical form of a model id/path for comparisons."""
    return name.strip().replace("\\", "/").rstrip("/").lower()


def names_match(left: str, right: str) -> bool:
    """Loose model-id match: equal, nested, or same basename."""
    a = normalize_name(left)
    b = normalize_name(right)
    if not a or not b:
        return False
    if a == b:
        return True
    if a.endswith("/" + b) or b.endswith("/" + a):
        return True
    return a.split("/")[-1] == b.split("/")[-1]
