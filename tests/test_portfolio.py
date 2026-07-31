import numpy as np
import pandas as pd
from geoquant import portfolio

def test_make_fx_map():
    holdings = [
        {"ccy": "USD"},
        {"ccy": "CHF"},
        {"ccy": "EUR"},
    ]
    # Dummy data_params and fetch_csv monkeypatch
    class DummyF:
        @staticmethod
        def fetch_csv(data_params, ticker):
            idx = pd.date_range("2020-01-01", periods=3)
            return pd.DataFrame({"Close": [1.1, 1.2, 1.3]}, index=idx)
        @staticmethod
        def sort_cols(df, ohlc):
            return df["Close"]
    orig_fetch_csv = portfolio.f1.fetch_csv
    orig_sort_cols = portfolio.f1.sort_cols
    portfolio.f1.fetch_csv = DummyF.fetch_csv
    portfolio.f1.sort_cols = DummyF.sort_cols
    fx_map = portfolio.make_fx_map(holdings, data_params={})
    assert "USDCHF" in fx_map and "EURCHF" in fx_map
    assert isinstance(fx_map["USDCHF"], pd.Series)
    assert isinstance(fx_map["EURCHF"], pd.Series)
    # Restore
    portfolio.f1.fetch_csv = orig_fetch_csv
    portfolio.f1.sort_cols = orig_sort_cols
