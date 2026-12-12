"""JSON conversion for public results."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def to_jsonable(obj):
    """Convert results (DataFrame, Series, numpy, NaN) to plain JSON types.

    Example:
        >>> json.dumps(to_jsonable(screen(df, items)))  # doctest: +SKIP
    """
    if isinstance(obj, pd.DataFrame):
        recs = obj.reset_index().to_dict(orient="records")
        return {"attrs": to_jsonable(dict(obj.attrs)), "rows": to_jsonable(recs)}
    if isinstance(obj, pd.Series):
        return to_jsonable(obj.to_dict())
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if obj is pd.NA or obj is None:
        return None
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj
