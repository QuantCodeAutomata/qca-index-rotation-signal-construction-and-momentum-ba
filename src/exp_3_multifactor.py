"""
Experiment 3: Multi-Factor Signal Enhancement

This module extends pure momentum with trend filters, volatility adjustments,
and composite signal construction for improved risk-adjusted returns.
"""
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize

from src.utils import cross_sectional_zscore
from src.exp_2_portfolio_backtest import PortfolioBacktester

sns.set_style('whitegrid')


class MultiFactorSignalConstructor:
    """
    Construct composite signals combining momentum, trend, and volatility factors.
    """
    
    def __init__(self, daily_prices: Dict[str, pd.DataFrame], 
                 monthly_returns: pd.DataFrame):
        """
        Initialize multi-factor constructor.
        
        Parameters
        ----------
        daily_prices : Dict[str, pd.DataFrame]
            Daily price data by ticker
        monthly_returns : pd.DataFrame
            Monthly returns
        """
        self.daily_prices = daily_prices
        self.monthly_returns = monthly_returns
    
    def compute_momentum_signal(self, lookback: int = 12, skip: int = 1) -> pd.DataFrame:
        """
        Compute momentum signal (from Exp 1).
        
        Parameters
        ----------
        lookback : int
            Lookback period in months
        skip : int
            Periods to skip
            
        Returns
        -------
        pd.DataFrame
            Momentum signals
        """
        signal_df = pd.DataFrame(index=self.monthly_returns.index,
                                 columns=self.monthly_returns.columns)
        
        for date_idx in range(lookback + skip, len(self.monthly_returns)):
            date = self.monthly_returns.index[date_idx]
            
            for ticker in self.monthly_returns.columns:
                returns_series = self.monthly_returns[ticker].iloc[:date_idx]
                
                if len(returns_series) >= lookback + skip:
                    lookback_returns = returns_series.iloc[-(lookback + skip):-skip]
                    cum_return = (1 + lookback_returns).prod() - 1
                    signal_df.loc[date, ticker] = cum_return
        
        return signal_df.astype(float)
    
    def compute_trend_signal(self, sma_window: int = 200) -> pd.DataFrame:
        """
        Compute trend signal based on 200-day SMA.
        
        Signal = 1 if price > SMA(200), else 0
        
        Parameters
        ----------
        sma_window : int
            SMA window in days
            
        Returns
        -------
        pd.DataFrame
            Trend signals (0 or 1) at month-end
        """
        month_end_dates = self.monthly_returns.index
        signal_df = pd.DataFrame(index=month_end_dates, 
                                 columns=self.monthly_returns.columns)
        
        for ticker in self.monthly_returns.columns:
            if ticker not in self.daily_prices:
                continue
            
            daily_data = self.daily_prices[ticker]
            
            if 'close' not in daily_data.columns or len(daily_data) < sma_window:
                continue
            
            # Compute SMA
            sma = daily_data['close'].rolling(sma_window).mean()
            
            # Check at each month-end
            for month_end in month_end_dates:
                # Find closest date
                closest_dates = daily_data.index[daily_data.index <= month_end]
                
                if len(closest_dates) == 0:
                    continue
                
                closest_date = closest_dates[-1]
                
                if closest_date in sma.index and not pd.isna(sma[closest_date]):
                    price = daily_data.loc[closest_date, 'close']
                    sma_val = sma[closest_date]
                    
                    signal_df.loc[month_end, ticker] = 1.0 if price > sma_val else 0.0
        
        return signal_df.astype(float)
    
    def compute_volatility_adjusted_momentum(self, lookback: int = 12, 
                                              skip: int = 1,
                                              vol_window: int = 63) -> pd.DataFrame:
        """
        Compute volatility-adjusted momentum.
        
        Signal = Momentum / Realized Volatility
        
        Parameters
        ----------
        lookback : int
            Momentum lookback (months)
        skip : int
            Skip periods
        vol_window : int
            Volatility window (trading days)
            
        Returns
        -------
        pd.DataFrame
            Volatility-adjusted momentum signals
        """
        momentum = self.compute_momentum_signal(lookback, skip)
        
        month_end_dates = self.monthly_returns.index
        vol_df = pd.DataFrame(index=month_end_dates,
                              columns=self.monthly_returns.columns)
        
        for ticker in self.monthly_returns.columns:
            if ticker not in self.daily_prices:
                continue
            
            daily_data = self.daily_prices[ticker]
            
            if 'close' not in daily_data.columns:
                continue
            
            # Daily returns
            daily_returns = daily_data['close'].pct_change()
            
            # Rolling volatility (annualized)
            rolling_vol = daily_returns.rolling(vol_window).std() * np.sqrt(252)
            
            for month_end in month_end_dates:
                closest_dates = daily_data.index[daily_data.index <= month_end]
                
                if len(closest_dates) == 0:
                    continue
                
                closest_date = closest_dates[-1]
                
                if closest_date in rolling_vol.index and not pd.isna(rolling_vol[closest_date]):
                    vol_df.loc[month_end, ticker] = rolling_vol[closest_date]
        
        vol_df = vol_df.astype(float)
        
        # Volatility-adjusted momentum
        vol_adj_mom = momentum / vol_df
        vol_adj_mom = vol_adj_mom.replace([np.inf, -np.inf], np.nan)
        
        return vol_adj_mom
    
    def create_composite_signal(self, momentum: pd.DataFrame, trend: pd.DataFrame,
                                 vol_mom: pd.DataFrame,
                                 weights: Optional[Dict[str, float]] = None) -> pd.DataFrame:
        """
        Create composite signal from multiple factors.
        
        Parameters
        ----------
        momentum : pd.DataFrame
            Momentum signal
        trend : pd.DataFrame
            Trend signal
        vol_mom : pd.DataFrame
            Volatility-adjusted momentum
        weights : Optional[Dict[str, float]]
            Signal weights (default: equal weight)
            
        Returns
        -------
        pd.DataFrame
            Composite signal
        """
        if weights is None:
            weights = {'momentum': 0.33, 'trend': 0.33, 'vol_mom': 0.34}
        
        # Normalize each signal cross-sectionally
        composite = pd.DataFrame(0.0, index=momentum.index, columns=momentum.columns)
        
        for date in momentum.index:
            signals_at_date = {}
            
            if date in momentum.index:
                mom_z = cross_sectional_zscore(momentum.loc[date], winsorize=3.0)
                signals_at_date['momentum'] = mom_z
            
            if date in trend.index:
                trend_z = cross_sectional_zscore(trend.loc[date], winsorize=3.0)
                signals_at_date['trend'] = trend_z
            
            if date in vol_mom.index:
                vol_z = cross_sectional_zscore(vol_mom.loc[date], winsorize=3.0)
                signals_at_date['vol_mom'] = vol_z
            
            # Weighted combination
            combined = pd.Series(0.0, index=momentum.columns)
            
            for signal_name, signal_values in signals_at_date.items():
                combined += weights.get(signal_name, 0) * signal_values
            
            composite.loc[date] = combined
        
        return composite
    
    def apply_cash_filter(self, signals: pd.DataFrame, trend: pd.DataFrame,
                          cash_return: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Apply cash filter: if top-ranked index is below SMA, move to cash.
        
        Parameters
        ----------
        signals : pd.DataFrame
            Composite signals
        trend : pd.DataFrame
            Trend signals (1 = above SMA, 0 = below)
        cash_return : pd.Series
            Cash (risk-free) returns
            
        Returns
        -------
        Tuple[pd.DataFrame, pd.Series]
            Filtered signals, cash indicator series
        """
        filtered_signals = signals.copy()
        cash_indicator = pd.Series(0, index=signals.index)
        
        for date in signals.index:
            if date not in trend.index:
                continue
            
            signals_at_date = signals.loc[date].dropna()
            trends_at_date = trend.loc[date].dropna()
            
            if len(signals_at_date) == 0:
                cash_indicator[date] = 1
                continue
            
            # Find top signal
            top_ticker = signals_at_date.idxmax()
            
            # Check trend
            if top_ticker in trends_at_date.index:
                if trends_at_date[top_ticker] == 0:  # Below SMA
                    cash_indicator[date] = 1
                    # Zero out all signals for this date
                    filtered_signals.loc[date] = 0.0
        
        return filtered_signals, cash_indicator
    
    def apply_volatility_targeting(self, returns: pd.Series, 
                                    target_vol: float = 0.10,
                                    vol_window: int = 63,
                                    max_leverage: float = 1.5) -> pd.Series:
        """
        Apply volatility targeting to returns.
        
        Parameters
        ----------
        returns : pd.Series
            Strategy returns
        target_vol : float
            Target annual volatility
        vol_window : int
            Lookback window for volatility estimation (in return periods)
        max_leverage : float
            Maximum leverage allowed
            
        Returns
        -------
        pd.Series
            Vol-targeted returns
        """
        # Estimate realized volatility
        realized_vol = returns.rolling(vol_window, min_periods=12).std() * np.sqrt(12)
        
        # Leverage multiplier
        leverage = target_vol / realized_vol
        leverage = leverage.clip(0.5, max_leverage)
        leverage = leverage.shift(1)  # Use lagged volatility
        leverage = leverage.fillna(1.0)
        
        # Scale returns
        scaled_returns = returns * leverage
        
        return scaled_returns


def run_experiment_3(daily_prices: Dict[str, pd.DataFrame],
                     monthly_returns: pd.DataFrame,
                     risk_free_rate: pd.Series,
                     results_dir: str = 'results') -> Dict:
    """
    Run complete Experiment 3 analysis.
    
    Parameters
    ----------
    daily_prices : Dict[str, pd.DataFrame]
        Daily price data
    monthly_returns : pd.DataFrame
        Monthly returns
    risk_free_rate : pd.Series
        Risk-free rate
    results_dir : str
        Results directory
        
    Returns
    -------
    Dict
        All results
    """
    print("\n" + "="*80)
    print("EXPERIMENT 3: Multi-Factor Signal Enhancement")
    print("="*80 + "\n")
    
    constructor = MultiFactorSignalConstructor(daily_prices, monthly_returns)
    
    # Compute individual signals
    print("Computing momentum signal...")
    momentum = constructor.compute_momentum_signal(lookback=12, skip=1)
    
    print("Computing trend signal (200-day SMA)...")
    trend = constructor.compute_trend_signal(sma_window=200)
    
    print("Computing volatility-adjusted momentum...")
    vol_mom = constructor.compute_volatility_adjusted_momentum(lookback=12, skip=1, vol_window=63)
    
    # Test different weight combinations
    weight_configs = {
        'Equal Weight': {'momentum': 0.33, 'trend': 0.33, 'vol_mom': 0.34},
        'Momentum Tilt': {'momentum': 0.50, 'trend': 0.25, 'vol_mom': 0.25},
        'Trend Tilt': {'momentum': 0.25, 'trend': 0.50, 'vol_mom': 0.25},
        'Vol-Adj Tilt': {'momentum': 0.25, 'trend': 0.25, 'vol_mom': 0.50}
    }
    
    # Create composite signals
    composite_signals = {}
    
    for name, weights in weight_configs.items():
        print(f"Creating composite signal: {name}...")
        composite = constructor.create_composite_signal(momentum, trend, vol_mom, weights)
        composite_signals[name] = composite
    
    # Backtest all variants
    backtester = PortfolioBacktester(monthly_returns, risk_free_rate)
    
    strategy_returns = {}
    
    # Pure momentum (baseline from Exp 2)
    print("\nBacktesting pure momentum...")
    gross_rets_mom, positions_mom = backtester.backtest_top_n_strategy(
        momentum, n_positions=1, equal_weight=True, rebalance_freq='monthly'
    )
    net_rets_mom = backtester.compute_net_returns(gross_rets_mom, positions_mom)
    strategy_returns['Pure Momentum'] = net_rets_mom
    
    # Composite signals
    for name, composite in composite_signals.items():
        print(f"Backtesting: {name}...")
        gross_rets, positions = backtester.backtest_top_n_strategy(
            composite, n_positions=1, equal_weight=True, rebalance_freq='monthly'
        )
        net_rets = backtester.compute_net_returns(gross_rets, positions)
        strategy_returns[name] = net_rets
    
    # Test cash filter on best composite
    best_composite = composite_signals['Equal Weight']
    print("\nTesting cash filter...")
    filtered_signals, cash_indicator = constructor.apply_cash_filter(
        best_composite, trend, risk_free_rate
    )
    
    gross_rets_filtered, positions_filtered = backtester.backtest_top_n_strategy(
        filtered_signals, n_positions=1, equal_weight=True, rebalance_freq='monthly'
    )
    
    # Manually apply cash returns when indicated
    for date in cash_indicator.index:
        if cash_indicator[date] == 1 and date in risk_free_rate.index:
            gross_rets_filtered[date] = risk_free_rate[date]
    
    net_rets_filtered = backtester.compute_net_returns(gross_rets_filtered, positions_filtered)
    strategy_returns['Composite + Cash Filter'] = net_rets_filtered
    
    # Volatility targeting on best strategy
    print("\nApplying volatility targeting...")
    vol_targeted_returns = constructor.apply_volatility_targeting(
        net_rets_filtered, target_vol=0.10, vol_window=36, max_leverage=1.5
    )
    strategy_returns['Composite + Vol Target'] = vol_targeted_returns
    
    # Performance comparison
    benchmark = backtester.compute_benchmark_returns('equal_weight')
    
    print("\nPerformance Comparison:")
    comparison = backtester.compare_strategies(strategy_returns, benchmark)
    print(comparison.to_string(index=False))
    
    # Plots
    backtester.plot_cumulative_returns(strategy_returns, benchmark,
                                        f'{results_dir}/exp3_cumulative_returns.png')
    backtester.plot_drawdowns(strategy_returns, f'{results_dir}/exp3_drawdowns.png')
    
    # Signal correlation analysis
    print("\nSignal Correlation Analysis:")
    signal_corr = pd.DataFrame({
        'Momentum': momentum.iloc[-120:].mean(),  # Last 10 years average
        'Trend': trend.iloc[-120:].mean(),
        'Vol_Adj_Mom': vol_mom.iloc[-120:].mean()
    }).corr()
    print(signal_corr)
    
    results = {
        'momentum': momentum,
        'trend': trend,
        'vol_mom': vol_mom,
        'composite_signals': composite_signals,
        'strategy_returns': strategy_returns,
        'comparison': comparison,
        'cash_indicator': cash_indicator,
        'signal_correlation': signal_corr
    }
    
    print("\n" + "="*80)
    print("EXPERIMENT 3 COMPLETE")
    print("="*80 + "\n")
    
    return results
