import numpy as np
import pandas as pd
from geoquant import indicators

def test_compute_atr():
    df = pd.DataFrame({
        "High": [10, 11, 12],
        "Low": [9, 9.5, 10],
        "Close": [9.5, 10.5, 11]
    })
    atr = indicators.compute_atr(df, window=2)
    assert isinstance(atr, pd.Series)
    assert len(atr) == 3
    assert np.all(atr >= 0)

def test_atr_ratchet_stop():
    close = pd.Series([10, 11, 12, 13])
    atr = pd.Series([1, 1, 1, 1])
    stop = indicators.atr_ratchet_stop(close, atr, mult=2)
    assert isinstance(stop, pd.Series)
    assert len(stop) == 4
    assert np.all(stop <= close)
