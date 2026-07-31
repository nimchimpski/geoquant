import pandas as pd
from geoquant import series_utils

def test_check_spikes():
    s = pd.Series([1, 1.1, 1.2, 1.5, 1.6])
    spikes = series_utils.check_spikes(s, max_logret=0.05, top_n=2, plot=False)
    assert len(spikes) == 2
    assert spikes.abs().max() > 0.05
