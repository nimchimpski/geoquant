import numpy as np
import pandas as pd
from geoquant import risk_matrix

def test_book_total_returns_basic():
    # Simple test: two assets, equal weights, constant returns
    rets_df = pd.DataFrame({
        'A': [0.01, 0.01, 0.01],
        'B': [0.02, 0.02, 0.02],
    })
    weights = pd.Series({'A': 0.5, 'B': 0.5})
    total, standalone, norm_contrib = risk_matrix.book_total_returns(rets_df, weights)
    # Compounded return for A: (1+0.01)^3 - 1
    # Compute expected values using log returns, matching the function
    log_a = np.log1p(0.01)
    log_b = np.log1p(0.02)
    expected_a = np.expm1(3 * log_a)
    expected_b = np.expm1(3 * log_b)
    expected_total = np.expm1(0.5 * 3 * log_a + 0.5 * 3 * log_b)
    # Check total return
    np.testing.assert_allclose(total, expected_total, rtol=1e-2)
    # Check standalone returns
    np.testing.assert_allclose(standalone['A'], expected_a, atol=7e-4)
    np.testing.assert_allclose(standalone['B'], expected_b, atol=7e-4)
    # Check normalized contributions (should sum to 1)
    assert abs(norm_contrib.sum() - 1.0) < 1e-6
    # Each normalized contribution should match the expected fraction using contrib.sum()
    contrib_a = 0.5 * expected_a
    contrib_b = 0.5 * expected_b
    contrib_sum = contrib_a + contrib_b
    np.testing.assert_allclose(norm_contrib['A'], contrib_a / contrib_sum, atol=7e-4)
    np.testing.assert_allclose(norm_contrib['B'], contrib_b / contrib_sum, atol=7e-4)
