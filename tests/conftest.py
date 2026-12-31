from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def bars() -> pd.DataFrame:
    rng = np.random.default_rng(34)
    dates = pd.bdate_range("2018-01-01", periods=900)
    close = 100 * np.exp(np.cumsum(rng.normal(.0004, .012, len(dates))))
    open_ = close * (1 + rng.normal(0, .003, len(dates)))
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * .99
    volume = rng.integers(100_000, 1_000_000, len(dates)).astype(float)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close,
                         "Volume": volume}, index=dates)
