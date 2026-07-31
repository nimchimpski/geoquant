import pandas as pd

from geoquant.exit_rules import evaluate_support_break, resolve_support_break_params


def test_evaluate_support_break_confirm_count():
    close = pd.Series([10.2, 10.0, 9.8, 9.7], index=pd.RangeIndex(4))
    out = evaluate_support_break(
        close,
        support=10.0,
        support_confirm_bars=2,
    )

    assert list(out["below_trigger"]) == [False, True, True, True]
    assert list(out["break_count"]) == [0, 1, 2, 3]
    assert list(out["confirmed_break"]) == [False, False, True, True]


def test_evaluate_support_break_with_atr_buffer():
    idx = pd.RangeIndex(4)
    close = pd.Series([10.2, 9.95, 9.85, 9.8], index=idx)
    atr = pd.Series([0.2, 0.2, 0.2, 0.2], index=idx)

    out = evaluate_support_break(
        close,
        support=10.0,
        support_confirm_bars=1,
        support_buffer_atr=0.5,
        atr=atr,
    )

    # trigger = 10.0 - 0.5 * 0.2 = 9.9
    assert list(out["trigger"]) == [9.9, 9.9, 9.9, 9.9]
    assert list(out["below_trigger"]) == [False, False, True, True]
    assert list(out["confirmed_break"]) == [False, False, True, True]


def test_resolve_support_break_params_alias_fallback():
    bars, buf = resolve_support_break_params(
        breakdown_confirm=3,
        ch_break_buffer=0.75,
    )
    assert bars == 3
    assert buf == 0.75


def test_resolve_support_break_params_canonical_priority():
    bars, buf = resolve_support_break_params(
        support_confirm_bars=2,
        support_buffer_atr=0.5,
        breakdown_confirm=4,
        ch_break_buffer=1.0,
    )
    assert bars == 2
    assert buf == 0.5
