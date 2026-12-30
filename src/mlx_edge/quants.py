"""MLX quantization-bit classification shared by the scanner and the hub."""

from __future__ import annotations

import re
from typing import Any

# mlx-lm loads 2/3/4/5/6/8-bit quants only; anything else is rejected early.
MLX_QUANT_BITS = {2, 3, 4, 5, 6, 8}

_BIT_RE = re.compile(r"(?i)(?:^|[-_/])(\d+)\s*-?bit(?:$|[-_])")


def quant_bit_count(cfg: dict[str, Any], path: Any, repo: str) -> int | None:
    """Bits of a checkpoint quant: config first, else the repo/folder name."""
    quant = cfg.get("quantization") or cfg.get("quantization_config") or {}
    if isinstance(quant, dict):
        raw = quant.get("bits") or quant.get("n_bits")
        if raw is not None:
            try:
                return int(raw)
            except (TypeError, ValueError):
                pass
    blob = f"{path.name} {repo}"
    match = _BIT_RE.search(blob)
    if match:
        return int(match.group(1))
    return None
