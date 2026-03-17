"""
Tests for utility functions.
"""
import pytest
import numpy as np
import pandas as pd
from src.utils import (
    compute_log_returns, compute_simple_returns, compute_cumulative_return,
    cross_sectional_rank, cross_sectional_zscore, compute_information_coefficient,
    compute_sharpe_ratio, compute_sortino_ratio, compute_max_drawdown,
    compute_cagr, compute_calmar_ratio, newey_west_ttest
)


def test_compute_simple_returns():
    """Test simple return calculation."""
    prices = pd.Series([100, 110, 105, 120], index=pd.date_range('2020-01-01', periods=4))
    returns = compute_simple_returns(prices)
    
    assert len(returns) == 4
    assert pd.isna(returns.iloc[0])
    assert abs(returns.iloc[1] - 0.10) < 1e-10
    # 105/110 - 1 = -0.0454545...
    assert abs(returns.iloc[2] - (105/110 - 1)) < 1e-10


def test_compute_log_returns():
    """Test log return calculation."""
    prices = pd.Series([100, 110, 105], index=pd.date_range('2020-01-01', periods=3))
    log_returns = compute_log_returns(prices)
    
    assert len(log_returns) == 3
    assert pd.isna(log_returns.iloc[0])
    assert abs(log_returns.iloc[1] - np.log(1.10)) < 1e-10


def test_compute_cumulative_return():
    """Test cumulative return over window."""
    returns = pd.Series([0.01, 0.02, 0.03, -0.01, 0.02])
    
    # 3-period cumulative with 1-period skip
    # Should use returns[-(3+1):-1] = returns[1:4] = [0.02, 0.03, -0.01]
    cum_ret = compute_cumulative_return(returns, periods=3, skip=1)
    
    expected = (1.02) * (1.03) * (0.99) - 1  # Skip last period, use 3 before that
    assert abs(cum_ret - expected) < 1e-10


def test_cross_sectional_rank():
    """Test cross-sectional ranking."""
    data = pd.Series([5, 2, 8, 1], index=['A', 'B', 'C', 'D'])
    ranks = cross_sectional_rank(data, ascending=False)
    
    assert ranks['C'] == 1  # Highest value gets rank 1
    assert ranks['D'] == 4  # Lowest value gets rank 4


def test_cross_sectional_zscore():
    """Test z-score normalization."""
    data = pd.Series([1, 2, 3, 4, 5])
    z = cross_sectional_zscore(data, winsorize=None)
    
    assert abs(z.mean()) < 1e-10
    assert abs(z.std() - 1.0) < 1e-10


def test_cross_sectional_zscore_winsorization():
    """Test z-score with winsorization."""
    data = pd.Series([1, 2, 3, 4, 100])  # Outlier
    z = cross_sectional_zscore(data, winsorize=2.0)
    
    # All values should be within [-2, 2]
    assert z.max() <= 2.0
    assert z.min() >= -2.0


def test_compute_information_coefficient():
    """Test IC calculation."""
    signals = pd.Series([0.1, 0.2, 0.3, 0.4], index=['A', 'B', 'C', 'D'])
    returns = pd.Series([0.01, 0.02, 0.03, 0.04], index=['A', 'B', 'C', 'D'])
    
    ic = compute_information_coefficient(signals, returns)
    
    # Perfect positive correlation
    assert abs(ic - 1.0) < 1e-10


def test_compute_sharpe_ratio():
    """Test Sharpe ratio calculation."""
    returns = pd.Series([0.01, 0.02, -0.01, 0.03, 0.01] * 12)  # 60 months
    rf = pd.Series([0.002] * 60)
    
    sharpe = compute_sharpe_ratio(returns, rf, annualization_factor=12)
    
    assert isinstance(sharpe, float)
    assert not np.isnan(sharpe)
    assert sharpe > 0  # Positive excess returns


def test_compute_sortino_ratio():
    """Test Sortino ratio calculation."""
    returns = pd.Series([0.01, 0.02, -0.01, 0.03, 0.01] * 12)
    rf = pd.Series([0.002] * 60)
    
    sortino = compute_sortino_ratio(returns, rf, annualization_factor=12)
    
    assert isinstance(sortino, float)
    assert not np.isnan(sortino)


def test_compute_max_drawdown():
    """Test maximum drawdown calculation."""
    returns = pd.Series([0.10, -0.05, -0.10, 0.05, 0.10])
    cumulative = (1 + returns).cumprod() - 1
    
    max_dd, peak, trough = compute_max_drawdown(cumulative)
    
    assert max_dd > 0
    assert max_dd <= 1.0
    assert peak is not None
    assert trough is not None


def test_compute_max_drawdown_no_drawdown():
    """Test max drawdown with only positive returns."""
    returns = pd.Series([0.01, 0.02, 0.03])
    cumulative = (1 + returns).cumprod() - 1
    
    max_dd, _, _ = compute_max_drawdown(cumulative)
    
    assert max_dd == 0.0


def test_compute_cagr():
    """Test CAGR calculation."""
    # 100% return over 24 months = 41.4% CAGR
    dates = pd.date_range('2020-01-01', periods=24, freq='ME')
    cumulative = pd.Series(np.linspace(0, 1.0, 24), index=dates)  # Linear to 100% over 24 months
    
    cagr = compute_cagr(cumulative, periods_per_year=12)
    
    # CAGR should be around 41.4% for doubling in 2 years
    assert 0.35 < cagr < 0.45


def test_compute_calmar_ratio():
    """Test Calmar ratio calculation."""
    cagr = 0.15
    max_dd = 0.20
    
    calmar = compute_calmar_ratio(cagr, max_dd)
    
    assert abs(calmar - 0.75) < 1e-10


def test_newey_west_ttest():
    """Test Newey-West t-test."""
    # Generate returns with positive mean
    np.random.seed(42)
    returns = pd.Series(np.random.normal(0.01, 0.02, 100))
    
    mean_ret, t_stat, p_val = newey_west_ttest(returns, lags=4)
    
    assert isinstance(mean_ret, float)
    assert isinstance(t_stat, float)
    assert isinstance(p_val, float)
    assert 0 <= p_val <= 1


def test_edge_case_empty_series():
    """Test functions with empty series."""
    empty = pd.Series([], dtype=float)
    
    returns = compute_simple_returns(empty)
    assert len(returns) == 0


def test_edge_case_single_value():
    """Test functions with single value."""
    single = pd.Series([100.0])
    
    returns = compute_simple_returns(single)
    assert len(returns) == 1
    assert pd.isna(returns.iloc[0])


def test_edge_case_all_nan():
    """Test with all NaN values."""
    nans = pd.Series([np.nan, np.nan, np.nan])
    
    z = cross_sectional_zscore(nans)
    # When all NaN, returns 0s
    assert (z == 0).all() or z.isna().all()


def test_sharpe_ratio_zero_volatility():
    """Test Sharpe ratio with zero volatility."""
    # Constant returns
    returns = pd.Series([0.01] * 60)
    rf = pd.Series([0.01] * 60)
    
    sharpe = compute_sharpe_ratio(returns, rf, annualization_factor=12)
    
    # Should be NaN or inf for zero excess return volatility
    assert np.isnan(sharpe) or np.isinf(sharpe)


def test_methodology_adherence_cumulative_return():
    """Test that cumulative returns follow product formula, not sum."""
    returns = pd.Series([0.10, 0.10, 0.10])
    
    cum_ret = compute_cumulative_return(returns, periods=3, skip=0)
    
    # Should be (1.1 * 1.1 * 1.1) - 1 = 0.331
    expected = 1.1**3 - 1
    assert abs(cum_ret - expected) < 1e-10


def test_methodology_adherence_skip_period():
    """Test that skip period correctly excludes most recent returns."""
    returns = pd.Series([0.01, 0.02, 0.03, 0.04, 0.05])
    
    # With skip=1, should use returns[0:4] (excluding last)
    cum_ret = compute_cumulative_return(returns, periods=4, skip=1)
    
    expected = (1.01) * (1.02) * (1.03) * (1.04) - 1
    assert abs(cum_ret - expected) < 1e-10
