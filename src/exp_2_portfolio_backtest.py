"""
Experiment 2: Index Rotation Portfolio Construction and Backtested Performance

This module implements portfolio construction strategies based on momentum signals,
computes transaction costs, and evaluates full risk-adjusted performance metrics.
"""
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from src.utils import (
    compute_sharpe_ratio, compute_sortino_ratio, compute_max_drawdown,
    compute_calmar_ratio, compute_cagr, compute_alpha_beta,
    compute_information_ratio, jobson_korkie_test, compute_turnover,
    newey_west_ttest
)

sns.set_style('whitegrid')


# Transaction cost assumptions (as percentage per trade)
TRANSACTION_COSTS = {
    'SPY': 0.001, 'DIA': 0.001, 'QQQ': 0.001,  # Large-cap
    'IWM': 0.002, 'MDY': 0.002, 'IJR': 0.002,  # Small/mid-cap
    'EFA': 0.003, 'EEM': 0.003  # International
}


class PortfolioBacktester:
    """
    Backtest rotation strategies with full performance attribution.
    """
    
    def __init__(self, monthly_returns: pd.DataFrame, risk_free_rate: pd.Series,
                 transaction_costs: Optional[Dict[str, float]] = None):
        """
        Initialize backtester.
        
        Parameters
        ----------
        monthly_returns : pd.DataFrame
            Monthly returns for all indices
        risk_free_rate : pd.Series
            Monthly risk-free rate
        transaction_costs : Optional[Dict[str, float]]
            Transaction costs by ticker (default uses TRANSACTION_COSTS)
        """
        self.monthly_returns = monthly_returns
        self.risk_free_rate = risk_free_rate.reindex(monthly_returns.index, method='ffill')
        self.transaction_costs = transaction_costs or TRANSACTION_COSTS
        
        # Default costs for tickers not in mapping
        self.default_tc = 0.002
    
    def get_transaction_cost(self, ticker: str) -> float:
        """Get transaction cost for a ticker."""
        return self.transaction_costs.get(ticker, self.default_tc)
    
    def backtest_top_n_strategy(self, signals: pd.DataFrame, n_positions: int = 1,
                                 equal_weight: bool = True,
                                 rebalance_freq: str = 'monthly') -> Tuple[pd.Series, pd.DataFrame]:
        """
        Backtest top-N rotation strategy.
        
        Parameters
        ----------
        signals : pd.DataFrame
            Signal scores (higher = better)
        n_positions : int
            Number of top positions to hold
        equal_weight : bool
            If True, equal weight positions; if False, weight by signal strength
        rebalance_freq : str
            'monthly' or 'quarterly'
            
        Returns
        -------
        Tuple[pd.Series, pd.DataFrame]
            Gross returns, position history
        """
        gross_returns = []
        positions_history = []
        current_weights = pd.Series(0.0, index=signals.columns)
        
        rebalance_months = self._get_rebalance_months(signals.index, rebalance_freq)
        
        for i, date in enumerate(signals.index):
            # Check if rebalancing month
            if date in rebalance_months:
                # Get signals for this date
                current_signals = signals.loc[date].dropna()
                
                if len(current_signals) == 0:
                    # Hold previous weights
                    target_weights = current_weights
                else:
                    # Select top N
                    top_n = current_signals.nlargest(min(n_positions, len(current_signals)))
                    
                    if equal_weight:
                        target_weights = pd.Series(0.0, index=signals.columns)
                        target_weights[top_n.index] = 1.0 / len(top_n)
                    else:
                        # Weight by normalized signal
                        signal_weights = top_n / top_n.sum()
                        target_weights = pd.Series(0.0, index=signals.columns)
                        target_weights[signal_weights.index] = signal_weights
                
                current_weights = target_weights
            
            # Record positions
            positions_history.append(current_weights.copy())
            
            # Compute return for this period
            period_return = (current_weights * self.monthly_returns.loc[date]).sum()
            gross_returns.append(period_return)
        
        gross_returns_series = pd.Series(gross_returns, index=signals.index)
        positions_df = pd.DataFrame(positions_history, index=signals.index)
        
        return gross_returns_series, positions_df
    
    def compute_transaction_costs_series(self, positions_df: pd.DataFrame,
                                          returns_df: pd.DataFrame) -> pd.Series:
        """
        Compute transaction costs from position changes.
        
        Parameters
        ----------
        positions_df : pd.DataFrame
            Position weights over time
        returns_df : pd.DataFrame
            Returns for computing drifted weights
            
        Returns
        -------
        pd.Series
            Transaction costs by period
        """
        tc_series = []
        
        for i in range(len(positions_df)):
            if i == 0:
                # First period: costs to establish positions
                tc = (positions_df.iloc[i].abs() * pd.Series({
                    ticker: self.get_transaction_cost(ticker) 
                    for ticker in positions_df.columns
                })).sum()
            else:
                # Compute drifted weights from previous period
                prev_weights = positions_df.iloc[i - 1]
                prev_returns = returns_df.iloc[i - 1]
                
                # Drifted weights
                portfolio_return = (prev_weights * prev_returns).sum()
                drifted_weights = prev_weights * (1 + prev_returns) / (1 + portfolio_return)
                drifted_weights = drifted_weights.fillna(0)
                
                # New target weights
                target_weights = positions_df.iloc[i]
                
                # Turnover
                weight_changes = (target_weights - drifted_weights).abs()
                
                # Costs
                tc = (weight_changes * pd.Series({
                    ticker: self.get_transaction_cost(ticker) 
                    for ticker in positions_df.columns
                })).sum()
            
            tc_series.append(tc)
        
        return pd.Series(tc_series, index=positions_df.index)
    
    def compute_net_returns(self, gross_returns: pd.Series, positions_df: pd.DataFrame) -> pd.Series:
        """
        Compute net returns after transaction costs.
        
        Parameters
        ----------
        gross_returns : pd.Series
            Gross returns
        positions_df : pd.DataFrame
            Position history
            
        Returns
        -------
        pd.Series
            Net returns
        """
        tc_series = self.compute_transaction_costs_series(positions_df, self.monthly_returns)
        net_returns = gross_returns - tc_series
        
        return net_returns
    
    def _get_rebalance_months(self, date_index: pd.DatetimeIndex, 
                              freq: str) -> List[pd.Timestamp]:
        """Get rebalancing dates."""
        if freq == 'monthly':
            return date_index.tolist()
        elif freq == 'quarterly':
            return [date for date in date_index if date.month in [3, 6, 9, 12]]
        else:
            return date_index.tolist()
    
    def compute_benchmark_returns(self, benchmark_type: str = 'equal_weight') -> pd.Series:
        """
        Compute benchmark returns.
        
        Parameters
        ----------
        benchmark_type : str
            'equal_weight': equal weight all indices, rebalanced monthly
            'spy': S&P 500 (SPY) buy-and-hold
            '60_40': 60% SPY, 40% bonds (approximated with risk-free rate * 1.5)
            
        Returns
        -------
        pd.Series
            Benchmark returns
        """
        if benchmark_type == 'equal_weight':
            # Equal weight all indices
            ew_returns = self.monthly_returns.mean(axis=1)
            return ew_returns
        
        elif benchmark_type == 'spy':
            if 'SPY' in self.monthly_returns.columns:
                return self.monthly_returns['SPY']
            else:
                # Use average of available indices
                return self.monthly_returns.mean(axis=1)
        
        elif benchmark_type == '60_40':
            spy_returns = self.monthly_returns['SPY'] if 'SPY' in self.monthly_returns.columns else self.monthly_returns.mean(axis=1)
            bond_proxy = self.risk_free_rate * 1.5  # Simple bond proxy
            
            return 0.6 * spy_returns + 0.4 * bond_proxy
        
        else:
            return self.monthly_returns.mean(axis=1)
    
    def compute_performance_metrics(self, returns: pd.Series, 
                                     benchmark_returns: Optional[pd.Series] = None,
                                     label: str = 'Strategy') -> Dict:
        """
        Compute comprehensive performance metrics.
        
        Parameters
        ----------
        returns : pd.Series
            Strategy returns
        benchmark_returns : Optional[pd.Series]
            Benchmark returns for alpha/beta calculation
        label : str
            Label for the strategy
            
        Returns
        -------
        Dict
            Performance metrics
        """
        # Align risk-free rate
        rf_aligned = self.risk_free_rate.reindex(returns.index, method='ffill').fillna(0)
        
        # Basic metrics
        cumulative_returns = (1 + returns).cumprod() - 1
        cagr = compute_cagr(cumulative_returns, periods_per_year=12)
        volatility = returns.std() * np.sqrt(12)
        
        sharpe = compute_sharpe_ratio(returns, rf_aligned, annualization_factor=12)
        sortino = compute_sortino_ratio(returns, rf_aligned, annualization_factor=12)
        
        max_dd, peak_date, trough_date = compute_max_drawdown(cumulative_returns)
        calmar = compute_calmar_ratio(cagr, max_dd)
        
        # Hit rate
        positive_months = (returns > 0).sum()
        hit_rate = positive_months / len(returns)
        
        metrics = {
            'Label': label,
            'CAGR_%': cagr * 100,
            'Volatility_%': volatility * 100,
            'Sharpe': sharpe,
            'Sortino': sortino,
            'Max_Drawdown_%': max_dd * 100,
            'Calmar': calmar,
            'Hit_Rate_%': hit_rate * 100,
            'N_months': len(returns)
        }
        
        # Alpha and Beta
        if benchmark_returns is not None:
            bm_aligned = benchmark_returns.reindex(returns.index)
            alpha, beta, t_stat, p_val = compute_alpha_beta(returns, bm_aligned, rf_aligned)
            ir = compute_information_ratio(returns, bm_aligned, annualization_factor=12)
            
            metrics['Alpha_%'] = alpha * 100
            metrics['Beta'] = beta
            metrics['Alpha_tstat'] = t_stat
            metrics['Alpha_pval'] = p_val
            metrics['Info_Ratio'] = ir
        
        return metrics
    
    def compare_strategies(self, strategy_returns: Dict[str, pd.Series],
                           benchmark_returns: pd.Series) -> pd.DataFrame:
        """
        Compare multiple strategies.
        
        Parameters
        ----------
        strategy_returns : Dict[str, pd.Series]
            Dictionary of strategy name -> returns
        benchmark_returns : pd.Series
            Benchmark returns
            
        Returns
        -------
        pd.DataFrame
            Comparison table
        """
        results = []
        
        # Add benchmark
        bm_metrics = self.compute_performance_metrics(benchmark_returns, label='Benchmark')
        results.append(bm_metrics)
        
        # Add strategies
        for name, returns in strategy_returns.items():
            metrics = self.compute_performance_metrics(returns, benchmark_returns, label=name)
            results.append(metrics)
        
        df = pd.DataFrame(results)
        
        return df
    
    def plot_cumulative_returns(self, strategy_returns: Dict[str, pd.Series],
                                 benchmark_returns: pd.Series,
                                 save_path: str = 'results/exp2_cumulative_returns.png') -> None:
        """
        Plot cumulative returns comparison.
        
        Parameters
        ----------
        strategy_returns : Dict[str, pd.Series]
            Strategy returns
        benchmark_returns : pd.Series
            Benchmark returns
        save_path : str
            Save path
        """
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Benchmark
        bm_cumulative = (1 + benchmark_returns).cumprod()
        ax.plot(bm_cumulative.index, bm_cumulative, label='Benchmark (Equal Weight)',
               linewidth=2, color='black', linestyle='--')
        
        # Strategies
        colors = plt.cm.tab10(np.linspace(0, 1, len(strategy_returns)))
        
        for (name, returns), color in zip(strategy_returns.items(), colors):
            cumulative = (1 + returns).cumprod()
            ax.plot(cumulative.index, cumulative, label=name, linewidth=2, color=color)
        
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Cumulative Return', fontsize=12)
        ax.set_title('Cumulative Returns: Rotation Strategies vs Benchmark', 
                    fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Cumulative returns plot saved to {save_path}")
    
    def plot_drawdowns(self, strategy_returns: Dict[str, pd.Series],
                       save_path: str = 'results/exp2_drawdowns.png') -> None:
        """
        Plot drawdown series.
        
        Parameters
        ----------
        strategy_returns : Dict[str, pd.Series]
            Strategy returns
        save_path : str
            Save path
        """
        fig, axes = plt.subplots(len(strategy_returns), 1, 
                                 figsize=(14, 4 * len(strategy_returns)))
        
        if len(strategy_returns) == 1:
            axes = [axes]
        
        for ax, (name, returns) in zip(axes, strategy_returns.items()):
            cumulative = (1 + returns).cumprod()
            running_max = cumulative.cummax()
            drawdown = (cumulative - running_max) / running_max
            
            ax.fill_between(drawdown.index, 0, drawdown * 100, alpha=0.3, color='red')
            ax.plot(drawdown.index, drawdown * 100, color='darkred', linewidth=1.5)
            ax.set_ylabel('Drawdown (%)')
            ax.set_title(f'{name}: Drawdown Over Time', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.axhline(0, color='black', linewidth=0.8)
        
        plt.xlabel('Date')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Drawdown plot saved to {save_path}")


def run_experiment_2(monthly_returns: pd.DataFrame, signals: pd.DataFrame,
                     risk_free_rate: pd.Series, results_dir: str = 'results') -> Dict:
    """
    Run complete Experiment 2 analysis.
    
    Parameters
    ----------
    monthly_returns : pd.DataFrame
        Monthly returns
    signals : pd.DataFrame
        Momentum signals (typically 12-month from Exp 1)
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
    print("EXPERIMENT 2: Portfolio Construction and Backtesting")
    print("="*80 + "\n")
    
    backtester = PortfolioBacktester(monthly_returns, risk_free_rate)
    
    # Strategy definitions
    strategies = {
        'Top-1 (Monthly)': {'n_positions': 1, 'freq': 'monthly'},
        'Top-2 EW (Monthly)': {'n_positions': 2, 'freq': 'monthly'},
        'Top-3 EW (Monthly)': {'n_positions': 3, 'freq': 'monthly'},
        'Top-1 (Quarterly)': {'n_positions': 1, 'freq': 'quarterly'},
    }
    
    # Backtest strategies
    strategy_gross_returns = {}
    strategy_net_returns = {}
    
    for name, params in strategies.items():
        print(f"Backtesting: {name}...")
        
        gross_rets, positions = backtester.backtest_top_n_strategy(
            signals, 
            n_positions=params['n_positions'],
            equal_weight=True,
            rebalance_freq=params['freq']
        )
        
        net_rets = backtester.compute_net_returns(gross_rets, positions)
        
        strategy_gross_returns[name] = gross_rets
        strategy_net_returns[name] = net_rets
    
    # Compute benchmarks
    benchmark_ew = backtester.compute_benchmark_returns('equal_weight')
    benchmark_spy = backtester.compute_benchmark_returns('spy')
    
    # Performance comparison - Gross returns
    print("\nPerformance Metrics (Gross Returns):")
    gross_comparison = backtester.compare_strategies(strategy_gross_returns, benchmark_ew)
    print(gross_comparison.to_string(index=False))
    
    # Performance comparison - Net returns
    print("\nPerformance Metrics (Net Returns):")
    net_comparison = backtester.compare_strategies(strategy_net_returns, benchmark_ew)
    print(net_comparison.to_string(index=False))
    
    # Plots
    backtester.plot_cumulative_returns(strategy_net_returns, benchmark_ew,
                                        f'{results_dir}/exp2_cumulative_returns.png')
    backtester.plot_drawdowns(strategy_net_returns, f'{results_dir}/exp2_drawdowns.png')
    
    # Statistical tests
    print("\nSharpe Ratio Comparison (Jobson-Korkie Test):")
    for name, returns in strategy_net_returns.items():
        z_stat, p_val = jobson_korkie_test(returns, benchmark_ew.reindex(returns.index))
        sig = '***' if p_val < 0.01 else ('**' if p_val < 0.05 else ('*' if p_val < 0.10 else ''))
        print(f"  {name:25s} vs Benchmark: z={z_stat:6.2f}, p={p_val:.4f} {sig}")
    
    results = {
        'strategy_gross_returns': strategy_gross_returns,
        'strategy_net_returns': strategy_net_returns,
        'benchmark_ew': benchmark_ew,
        'benchmark_spy': benchmark_spy,
        'gross_comparison': gross_comparison,
        'net_comparison': net_comparison
    }
    
    print("\n" + "="*80)
    print("EXPERIMENT 2 COMPLETE")
    print("="*80 + "\n")
    
    return results
