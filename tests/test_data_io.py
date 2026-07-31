import pandas as pd
import pytest

from geoquant import data_io
from geoquant import books


def test_with_data_window_preserves_base_and_sets_window():
    base = {
        'datasource': 'ibkr',
        'fetch_policy': 'cache_only',
        'max_age': 24,
        'start': pd.Timestamp('2026-01-01'),
        'end': pd.Timestamp('2026-01-31'),
    }

    out = data_io.with_data_window(
        base,
        start=pd.Timestamp('2026-02-01'),
        end=pd.Timestamp('2026-02-28'),
        max_age=8,
    )

    assert base['start'] == pd.Timestamp('2026-01-01')
    assert base['max_age'] == 24
    assert out['start'] == pd.Timestamp('2026-02-01')
    assert out['end'] == pd.Timestamp('2026-02-28')
    assert out['max_age'] == 8
    assert out['fetch_policy'] == 'cache_only'


def test_fetch_csv_cache_only_uses_stale_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(data_io, 'CACHE_DIR', tmp_path)
    monkeypatch.setattr(data_io, 'is_fresh', lambda path, max_age: False)

    def _should_not_fetch(*args, **kwargs):
        raise AssertionError('network fetch should not run under cache_only')

    monkeypatch.setattr(data_io, '_fetch_ibkr_bars', _should_not_fetch)

    idx = pd.to_datetime(['2026-05-28', '2026-05-29'])
    cached = pd.DataFrame(
        {
            'Open': [42.2, 42.4],
            'High': [42.5, 42.6],
            'Low': [41.9, 42.0],
            'Close': [42.3, 42.1],
            'Volume': [1000, 1200],
        },
        index=idx,
    )
    cached.to_csv(tmp_path / 'ULVR.LSE.csv')

    params = {
        'start': pd.Timestamp('2026-05-01'),
        'cache_horizon': pd.Timestamp('2010-01-01'),
        'datasource': 'ibkr',
        'fetch_policy': 'cache_only',
        'max_age': 0,
        'end': pd.Timestamp('2026-06-01'),
        'api_token': None,
    }

    out = data_io.fetch_csv('ULVR.LSE', params)

    assert list(out.index) == list(idx)
    assert list(out['Close']) == [42.3, 42.1]


def test_fetch_csv_cache_only_missing_cache_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(data_io, 'CACHE_DIR', tmp_path)
    monkeypatch.setattr(data_io, 'is_fresh', lambda path, max_age: False)

    params = {
        'start': pd.Timestamp('2026-05-01'),
        'cache_horizon': pd.Timestamp('2010-01-01'),
        'datasource': 'ibkr',
        'fetch_policy': 'cache_only',
        'max_age': 0,
        'end': pd.Timestamp('2026-06-01'),
        'api_token': None,
    }

    with pytest.raises(FileNotFoundError, match='fetch_policy=cache_only'):
        data_io.fetch_csv('ULVR.LSE', params)


def test_resolve_gbx_prefers_meta_and_detects_mismatch(monkeypatch):
    monkeypatch.setattr(data_io, 'read_gbx', lambda ticker: True)

    original_pos = books.POS['ULVR']['gbx']
    monkeypatch.setitem(books.POS['ULVR'], 'gbx', False)

    with pytest.raises(ValueError, match='GBX mismatch'):
        data_io.resolve_gbx('ULVR.LSE')

    monkeypatch.setitem(books.POS['ULVR'], 'gbx', original_pos)


def test_resolve_gbx_falls_back_to_books_pos(monkeypatch):
    monkeypatch.setattr(data_io, 'read_gbx', lambda ticker: None)
    monkeypatch.setitem(books.POS['ULVR'], 'gbx', True)

    assert data_io.resolve_gbx('ULVR.LSE') is True


def test_resolve_gbx_raises_when_unknown(monkeypatch):
    monkeypatch.setattr(data_io, 'read_gbx', lambda ticker: None)

    with pytest.raises(ValueError, match='GBX status unknown'):
        data_io.resolve_gbx('UNKNOWN.LSE')


def test_fetch_csv_normalized_applies_gbx_conversion(monkeypatch):
    idx = pd.to_datetime(['2026-05-29'])
    raw = pd.DataFrame(
        {
            'Open': [4170.0],
            'High': [4200.0],
            'Low': [4150.0],
            'Close': [4180.0],
            'Volume': [1000],
        },
        index=idx,
    )

    monkeypatch.setattr(data_io, 'fetch_csv', lambda *args, **kwargs: raw)
    monkeypatch.setattr(data_io, 'resolve_gbx', lambda ticker: True)

    out, gbx = data_io.fetch_csv_normalized('ULVR.LSE', {'start': idx[0]}, return_gbx=True)

    assert gbx is True
    assert out.loc[idx[0], 'Close'] == 41.8
    assert out.loc[idx[0], 'Open'] == 41.7
    assert out.loc[idx[0], 'Volume'] == 1000


def test_fetch_csv_normalized_leaves_non_gbx_unchanged(monkeypatch):
    idx = pd.to_datetime(['2026-05-29'])
    raw = pd.DataFrame(
        {
            'Open': [99.0],
            'High': [101.0],
            'Low': [98.0],
            'Close': [100.0],
            'Volume': [500],
        },
        index=idx,
    )

    monkeypatch.setattr(data_io, 'fetch_csv', lambda *args, **kwargs: raw)
    monkeypatch.setattr(data_io, 'resolve_gbx', lambda ticker: False)

    out = data_io.fetch_csv_normalized('XMWX.LSE', {'start': idx[0]})

    assert out.equals(raw)