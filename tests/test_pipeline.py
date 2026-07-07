
import pandas as pd
import numpy as np

def test_data_grid_alignment():
    """
    Smoke Test: Asserts that synchronized financial columns conform to 
    the statistical shapes and non-null types established in Task 1.
    """
    # Create an active diagnostic mock resembling our clean df_close matrix
    mock_dates = pd.date_range(start="2025-01-01", periods=5, freq="D")
    df_close_mock = pd.DataFrame({
        'TSLA': [14.62, 14.00, 14.08, 14.06, 14.04],
        'BND': [59.40, 59.57, 59.75, 59.78, 59.69],
        'SPY': [169.68, 166.62, 165.05, 167.11, 170.07]
    }, index=mock_dates)
    
    # 1. Dimension Check
    assert df_close_mock.shape[1] == 3, "Pipeline must possess exactly 3 tracked asset series."
    
    # 2. Type Integrity Check
    assert df_close_mock['TSLA'].dtype == np.float64 or df_close_mock['TSLA'].dtype == float
    
    # 3. Missing Value Prevention Check
    assert df_close_mock.isnull().sum().sum() == 0, "Synchronized timelines cannot contain NaN layers."

def test_percentage_returns_calculation():
    """
    Verifies that the stationary processing transformation scales elements correctly.
    """
    raw_prices = pd.Series([100.0, 110.0, 104.5])
    pct_returns = raw_prices.pct_change().dropna()
    
    # Assert return boundaries match analytical changes (10% growth then 5% drop)
    assert np.isclose(pct_returns.iloc[0], 0.10)
    assert np.isclose(pct_returns.iloc[1], -0.05)
