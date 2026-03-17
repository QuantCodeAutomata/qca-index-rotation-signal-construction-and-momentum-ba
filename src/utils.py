"""
Utility functions for index rotation experiments.
"""
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
import warnings

warnings.filterwarnings('ignore')


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """
    Compute log returns from price series.
    
    Parameters
    ----------
    prices : pd.Series
        Price series indexed by date
        
    Returns
    -------
    pd.Series
        Log returns
    """
    return np.log(prices / prices.shift(1))


def compute_simple_returns(prices: pd.Series) -> pd.Series:
    """
    Compute simple returns from price series.
    
    Parameters
    ----------
    prices : pd.Series
        Price series indexed by date
        
    Returns
    -------
    pd.Series
        Simple returns
    """
    return prices.pct_change()


def compute_cumulative_return(returns: pd.Series, periods: int, skip: int = 1) -> float:
    """
    Compute cumulative return over a lookback window.
    
    Parameters
    ----------
    returns : pd.Series
        Simple return series
    periods : int
        Number of periods to look back
    skip : int
        Number of most recent periods to skip (default 1, following Jegadeesh-Titman)
        
    Returns
    -------
    float
        Cumulative return over the window
    """
    if len(returns) < periods + skip:
        return np.nan
    
    window_returns = returns.iloc[-(periods + skip):-skip] if skip > 0 else returns.iloc[-periods:]
    
    return (1 + window_returns).prod() - 1


def cross_sectional_rank(data: pd.Series, ascending: bool = False) -> pd.Series:
    """
    Compute cross-sectional ranks.
    
    Parameters
    ----------
    data : pd.Series
        Data to rank
    ascending : bool
        If True, smallest value gets rank 1
        
    Returns
    -------
    pd.Series
        Ranks (1 = highest unless ascending=True)
    """
    return data.rank(ascending=ascending, method='average')


def cross_sectional_zscore(data: pd.Series, winsorize: float = 3.0) -> pd.Series:
    """
    Compute cross-sectional z-scores with optional winsorization.
    
    Parameters
    ----------
    data : pd.Series
        Data to standardize
    winsorize : float
        Number of standard deviations for winsorization
        
    Returns
    -------
    pd.Series
        Z-scores
    """
    mean = data.mean()
    std = data.std()
    
    if std == 0 or np.isnan(std):
        return pd.Series(0, index=data.index)
    
    z = (data - mean) / std
    
    if winsorize is not None:
        z = z.clip(-winsorize, winsorize)
    
    return z


def compute_information_coefficient(signals: pd.Series, returns: pd.Series) -> float:
    """
    Compute Information Coefficient (Spearman rank correlation).
    
    Parameters
    ----------
    signals : pd.Series
        Signal values at time t
    returns : pd.Series
        Subsequent returns at time t+1
        
    Returns
    -------
    float
        Spearman correlation coefficient
    """
    valid_mask = ~(signals.isna() | returns.isna())
    
    if valid_mask.sum() < 2:
        return np.nan
    
    corr, _ = stats.spearmanr(signals[valid_mask], returns[valid_mask])
    
    return corr


def newey_west_ttest(returns: pd.Series, lags: int = 4) -> Tuple[float, float, float]:
    """
    Compute t-statistic with Newey-West standard errors.
    
    Parameters
    ----------
    returns : pd.Series
        Return series to test
    lags : int
        Number of lags for HAC covariance
        
    Returns
    -------
    Tuple[float, float, float]
        Mean return, t-statistic, p-value
    """
    from statsmodels.stats.sandwich_covariance import cov_hac
    
    y = returns.dropna().values.reshape(-1, 1)
    
    if len(y) < lags + 2:
        return np.nan, np.nan, np.nan
    
    X = np.ones_like(y)
    
    model = OLS(y, X)
    results = model.fit(cov_type='HAC', cov_kwds={'maxlags': lags})
    
    mean_return = results.params[0]
    t_stat = results.tvalues[0]
    p_value = results.pvalues[0]
    
    return mean_return, t_stat, p_value


def compute_sharpe_ratio(returns: pd.Series, risk_free: pd.Series, annualization_factor: int = 12) -> float:
    """
    Compute annualized Sharpe ratio.
    
    Parameters
    ----------
    returns : pd.Series
        Return series
    risk_free : pd.Series
        Risk-free rate series (aligned with returns)
    annualization_factor : int
        Factor to annualize (12 for monthly, 252 for daily)
        
    Returns
    -------
    float
        Annualized Sharpe ratio
    """
    excess_returns = returns - risk_free
    
    mean_excess = excess_returns.mean()
    std_excess = excess_returns.std()
    
    if std_excess == 0 or np.isnan(std_excess):
        return np.nan
    
    sharpe = (mean_excess / std_excess) * np.sqrt(annualization_factor)
    
    return sharpe


def compute_sortino_ratio(returns: pd.Series, risk_free: pd.Series, annualization_factor: int = 12) -> float:
    """
    Compute annualized Sortino ratio.
    
    Parameters
    ----------
    returns : pd.Series
        Return series
    risk_free : pd.Series
        Risk-free rate series
    annualization_factor : int
        Annualization factor
        
    Returns
    -------
    float
        Annualized Sortino ratio
    """
    excess_returns = returns - risk_free
    
    mean_excess = excess_returns.mean()
    downside_returns = excess_returns[excess_returns < 0]
    
    if len(downside_returns) == 0:
        return np.inf
    
    downside_std = downside_returns.std()
    
    if downside_std == 0 or np.isnan(downside_std):
        return np.nan
    
    sortino = (mean_excess / downside_std) * np.sqrt(annualization_factor)
    
    return sortino


def compute_max_drawdown(cumulative_returns: pd.Series) -> Tuple[float, pd.Timestamp, pd.Timestamp]:
    """
    Compute maximum drawdown from cumulative return series.
    
    Parameters
    ----------
    cumulative_returns : pd.Series
        Cumulative return series (not log)
        
    Returns
    -------
    Tuple[float, pd.Timestamp, pd.Timestamp]
        Max drawdown (positive value), peak date, trough date
    """
    wealth_index = 1 + cumulative_returns
    cummax = wealth_index.cummax()
    drawdown = (cummax - wealth_index) / cummax
    
    max_dd = drawdown.max()
    
    if max_dd == 0:
        return 0.0, None, None
    
    trough_date = drawdown.idxmax()
    peak_date = wealth_index.loc[:trough_date].idxmax()
    
    return max_dd, peak_date, trough_date


def compute_calmar_ratio(cagr: float, max_drawdown: float) -> float:
    """
    Compute Calmar ratio.
    
    Parameters
    ----------
    cagr : float
        Compound annual growth rate
    max_drawdown : float
        Maximum drawdown (positive value)
        
    Returns
    -------
    float
        Calmar ratio
    """
    if max_drawdown == 0:
        return np.inf
    
    return cagr / max_drawdown


def compute_cagr(cumulative_returns: pd.Series, periods_per_year: int = 12) -> float:
    """
    Compute compound annual growth rate.
    
    Parameters
    ----------
    cumulative_returns : pd.Series
        Cumulative return series
    periods_per_year : int
        Number of periods per year
        
    Returns
    -------
    float
        CAGR
    """
    if len(cumulative_returns) == 0:
        return np.nan
    
    total_return = cumulative_returns.iloc[-1]
    n_periods = len(cumulative_returns)
    n_years = n_periods / periods_per_year
    
    if n_years == 0:
        return np.nan
    
    cagr = (1 + total_return) ** (1 / n_years) - 1
    
    return cagr


def compute_alpha_beta(portfolio_returns: pd.Series, benchmark_returns: pd.Series, 
                       risk_free: pd.Series) -> Tuple[float, float, float, float]:
    """
    Compute Jensen's alpha and market beta.
    
    Parameters
    ----------
    portfolio_returns : pd.Series
        Portfolio return series
    benchmark_returns : pd.Series
        Benchmark return series
    risk_free : pd.Series
        Risk-free rate series
        
    Returns
    -------
    Tuple[float, float, float, float]
        Alpha (annualized), Beta, t-stat of alpha, p-value
    """
    excess_portfolio = portfolio_returns - risk_free
    excess_benchmark = benchmark_returns - risk_free
    
    valid_mask = ~(excess_portfolio.isna() | excess_benchmark.isna())
    
    if valid_mask.sum() < 10:
        return np.nan, np.nan, np.nan, np.nan
    
    y = excess_portfolio[valid_mask].values
    X = add_constant(excess_benchmark[valid_mask].values)
    
    model = OLS(y, X)
    results = model.fit(cov_type='HAC', cov_kwds={'maxlags': 4})
    
    alpha_monthly = results.params[0]
    beta = results.params[1]
    alpha_annualized = alpha_monthly * 12
    t_stat = results.tvalues[0]
    p_value = results.pvalues[0]
    
    return alpha_annualized, beta, t_stat, p_value


def compute_information_ratio(portfolio_returns: pd.Series, benchmark_returns: pd.Series,
                               annualization_factor: int = 12) -> float:
    """
    Compute Information Ratio.
    
    Parameters
    ----------
    portfolio_returns : pd.Series
        Portfolio return series
    benchmark_returns : pd.Series
        Benchmark return series
    annualization_factor : int
        Annualization factor
        
    Returns
    -------
    float
        Annualized Information Ratio
    """
    active_returns = portfolio_returns - benchmark_returns
    
    mean_active = active_returns.mean()
    std_active = active_returns.std()
    
    if std_active == 0 or np.isnan(std_active):
        return np.nan
    
    ir = (mean_active / std_active) * np.sqrt(annualization_factor)
    
    return ir


def jobson_korkie_test(returns_a: pd.Series, returns_b: pd.Series) -> Tuple[float, float]:
    """
    Test difference in Sharpe ratios using Jobson-Korkie with Memmel correction.
    
    Parameters
    ----------
    returns_a : pd.Series
        Returns of strategy A
    returns_b : pd.Series
        Returns of strategy B
        
    Returns
    -------
    Tuple[float, float]
        z-statistic, p-value
    """
    n = len(returns_a)
    
    mu_a = returns_a.mean()
    mu_b = returns_b.mean()
    sigma_a = returns_a.std()
    sigma_b = returns_b.std()
    
    sharpe_a = mu_a / sigma_a
    sharpe_b = mu_b / sigma_b
    
    rho = returns_a.corr(returns_b)
    
    # Memmel (2003) variance formula
    variance = (1 / n) * (
        2 - 2 * rho + 
        0.5 * sharpe_a**2 + 
        0.5 * sharpe_b**2 - 
        1.5 * rho * sharpe_a * sharpe_b
    )
    
    if variance <= 0:
        return np.nan, np.nan
    
    z_stat = (sharpe_a - sharpe_b) / np.sqrt(variance)
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
    
    return z_stat, p_value


def compute_portfolio_weights(positions: pd.Series) -> pd.Series:
    """
    Normalize positions to portfolio weights summing to 1.
    
    Parameters
    ----------
    positions : pd.Series
        Position sizes (can be dollar amounts or relative sizes)
        
    Returns
    -------
    pd.Series
        Normalized weights
    """
    total = positions.sum()
    
    if total == 0 or np.isnan(total):
        return pd.Series(0, index=positions.index)
    
    return positions / total


def compute_turnover(weights_before: pd.Series, weights_after: pd.Series) -> float:
    """
    Compute portfolio turnover.
    
    Parameters
    ----------
    weights_before : pd.Series
        Portfolio weights before rebalancing
    weights_after : pd.Series
        Portfolio weights after rebalancing
        
    Returns
    -------
    float
        Turnover (sum of absolute weight changes)
    """
    all_assets = weights_before.index.union(weights_after.index)
    
    w_before = weights_before.reindex(all_assets, fill_value=0)
    w_after = weights_after.reindex(all_assets, fill_value=0)
    
    turnover = (w_after - w_before).abs().sum()
    
    return turnover


def create_quintiles(data: pd.Series, n_quantiles: int = 5) -> pd.Series:
    """
    Assign data to quantiles.
    
    Parameters
    ----------
    data : pd.Series
        Data to split into quantiles
    n_quantiles : int
        Number of quantiles
        
    Returns
    -------
    pd.Series
        Quantile assignments (1 to n_quantiles)
    """
    return pd.qcut(data.rank(method='first'), q=n_quantiles, labels=range(1, n_quantiles + 1))


def save_results_to_markdown(results_dict: Dict, filepath: str, mode: str = 'a') -> None:
    """
    Save results dictionary to markdown file.
    
    Parameters
    ----------
    results_dict : Dict
        Dictionary containing results
    filepath : str
        Path to markdown file
    mode : str
        File open mode ('a' for append, 'w' for write)
    """
    with open(filepath, mode) as f:
        for key, value in results_dict.items():
            if isinstance(value, pd.DataFrame):
                f.write(f"\n### {key}\n\n")
                f.write(value.to_markdown())
                f.write("\n\n")
            elif isinstance(value, dict):
                f.write(f"\n### {key}\n\n")
                for k, v in value.items():
                    f.write(f"- **{k}**: {v}\n")
                f.write("\n")
            else:
                f.write(f"\n### {key}\n\n{value}\n\n")
