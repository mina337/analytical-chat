"""What every agent tool returns: `data` is the compact JSON the LLM reasons over; `map`, `table` and `chart` feed the UI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ToolResult:
    data: Any
    map: list = field(default_factory=list)
    table: pd.DataFrame | None = None
    chart: dict | None = None
    area: Any = None


def rounded(value, digits: int = 2):
    if isinstance(value, dict):
        return {key: rounded(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(item, digits) for item in value]
    if isinstance(value, (float, np.floating)):
        return None if np.isnan(value) else round(float(value), digits)
    if isinstance(value, np.integer):
        return int(value)
    return value
