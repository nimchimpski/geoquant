import pathlib
import pandas as pd
from unittest.mock import MagicMock, patch
from geoquant import books_functions


# ── get_combined_nav_chf ──────────────────────────────────────────────────────

import sys

def _make_ib_mock(net_liq_value: str):
    """Return a mock IB instance and patch ib_insync in sys.modules."""
    mock_ib_insync = MagicMock()
    mock_val = MagicMock()
    mock_val.tag = 'NetLiquidation'
    mock_val.value = net_liq_value
    mock_ib = MagicMock()
    mock_ib.accountValues.return_value = [mock_val]
    return mock_ib, mock_ib_insync


def test_get_combined_nav_chf_returns_netliquidation():
    """Returns the NetLiquidation float from the mocked IB account."""
    mock_ib, mock_ib_insync = _make_ib_mock('123456.78')
    with patch.dict(sys.modules, {'ib_insync': mock_ib_insync}), \
         patch('geoquant.books._IBKR_ACCOUNT', 'U_TEST'):
        result = books_functions.get_combined_nav_chf(mock_ib)
    assert result == 123456.78
    assert isinstance(result, float)


def test_get_combined_nav_chf_no_ajbell():
    """Result must equal NetLiquidation exactly — no AJ Bell addition."""
    mock_ib, mock_ib_insync = _make_ib_mock('50000.00')
    with patch.dict(sys.modules, {'ib_insync': mock_ib_insync}), \
         patch('geoquant.books._IBKR_ACCOUNT', 'U_TEST'):
        result = books_functions.get_combined_nav_chf(mock_ib)
    assert result == 50000.0


# ── get_combined_nav_chf_cached ───────────────────────────────────────────────

def _write_csv(path: pathlib.Path, close: float):
    """Write a minimal single-row price CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({'Date': ['2026-01-02'], 'Close': [close]})
    df.to_csv(path, index=False)


def test_get_combined_nav_chf_cached_basic(tmp_path):
    """Equity value computed correctly from cached prices (GBP pence and USD)."""
    _write_csv(tmp_path / 'GBPCHF.FOREX.csv', 1.25)   # 1 GBP = 1.25 CHF
    _write_csv(tmp_path / 'USDCHF.FOREX.csv', 0.90)   # 1 USD = 0.90 CHF
    _write_csv(tmp_path / 'EMIM.LSE.csv', 2000.0)     # pence → GBP → CHF
    _write_csv(tmp_path / 'SCHC.US.csv',  50.0)        # USD → CHF

    fake_ibkr_book = [
        {'name': 'EMIM', 'ticker': 'EMIM.LSE', 'ccy': 'GBP', 'gbx': True,  'position': 100},
        {'name': 'SCHC', 'ticker': 'SCHC.US',  'ccy': 'USD', 'gbx': False, 'position': 200},
    ]
    fake_cash_book = []

    with patch.object(books_functions, '_combined_books_for_nav',
                      return_value=(fake_ibkr_book, fake_cash_book)):
        result = books_functions.get_combined_nav_chf_cached(str(tmp_path))

    # EMIM: 100 * (2000/100) * 1.25 = 2500 CHF
    # SCHC: 200 * 50 * 0.90 = 9000 CHF
    assert abs(result - 11500.0) < 0.01


def test_get_combined_nav_chf_cached_includes_cash(tmp_path):
    """Cash positions are added to the total."""
    _write_csv(tmp_path / 'GBPCHF.FOREX.csv', 1.25)
    _write_csv(tmp_path / 'USDCHF.FOREX.csv', 0.90)

    fake_ibkr_book = []
    fake_cash_book = [
        {'name': 'CASH_CHF', 'type': 'cash', 'ccy': 'CHF', 'amount': 5000},
        {'name': 'CASH_GBP', 'type': 'cash', 'ccy': 'GBP', 'amount': 1000,
         'ticker': 'GBPCHF.FOREX'},
    ]

    with patch.object(books_functions, '_combined_books_for_nav',
                      return_value=(fake_ibkr_book, fake_cash_book)):
        result = books_functions.get_combined_nav_chf_cached(str(tmp_path))

    # CHF 5000 + GBP 1000 * 1.25 = 6250
    assert abs(result - 6250.0) < 0.01


def test_get_combined_nav_chf_cached_missing_fx_raises(tmp_path):
    """Raises RuntimeError if FX CSVs are absent."""
    import pytest
    with patch.object(books_functions, '_combined_books_for_nav',
                      return_value=([], [])):
        with pytest.raises(RuntimeError, match='GBPCHF.FOREX.csv'):
            books_functions.get_combined_nav_chf_cached(str(tmp_path))


def test_get_combined_nav_chf_cached_missing_equity_skipped(tmp_path):
    """Missing equity cache file is skipped with a warning, not a crash."""
    _write_csv(tmp_path / 'GBPCHF.FOREX.csv', 1.25)
    _write_csv(tmp_path / 'USDCHF.FOREX.csv', 0.90)
    # No XMWX.LSE.csv — should be skipped

    fake_ibkr_book = [
        {'name': 'XMWX', 'ticker': 'XMWX.LSE', 'ccy': 'GBP', 'gbx': False, 'position': 100},
    ]

    with patch.object(books_functions, '_combined_books_for_nav',
                      return_value=(fake_ibkr_book, [])):
        result = books_functions.get_combined_nav_chf_cached(str(tmp_path))

    assert result == 0.0


# ── make_book ─────────────────────────────────────────────────────────────────

def test_make_book():
    weights = {"XMWX": 0.5, "VUAG": 0.5}
    # Patch books.POS for test
    import geoquant.books
    geoquant.books.POS = {
        "XMWX": {"ticker": "XMWX.LSE", "ccy": "GBP", "gbx": False},
        "VUAG": {"ticker": "VUAG.LSE", "ccy": "GBP", "gbx": False},
    }
    book = books_functions.make_book(weights)
    assert isinstance(book, list)
    assert len(book) == 2
    assert all("ticker" in pos for pos in book)
