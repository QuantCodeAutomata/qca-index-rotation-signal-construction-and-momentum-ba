"""
Experiment 1: Index Rotation Signal Construction and Momentum-Based Ranking

This module implements momentum signal construction, cross-sectional ranking,
and signal quality evaluation following Jegadeesh-Titman methodology.
"""
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from src.utils import (
    compute_simple_returns, compute_cumulative_return, cross_sectional_rank,
    compute_information_coefficient, newey_west_ttest, cross_sectional_zscore,
    create_quintiles
)

sns.set_style('whitegrid')


class MomentumSignalConstructor:
    """
    Construct and evaluate momentum-based rotation signals.
    """
    
    def __init__(self, monthly_returns: pd.DataFrame):
        """
        Initialize signal constructor.
        
        Parameters
        ----------
        monthly_returns : pd.DataFrame
            Monthly returns for all indices (rows=dates, cols=tickers)
        """
        self.monthly_returns = monthly_returns
        self.signals = {}
        
    def compute_momentum_signals(self, lookback_windows: List[int] = [1, 3, 6, 12],
                                  skip_periods: int = 1) -> Dict[int, pd.DataFrame]:
        """
        Compute momentum signals for multiple lookback windows.
        
        Following Jegadeesh-Titman convention: skip most recent month to avoid reversal.
        
        Parameters
        ----------
        lookback_windows : List[int]
            List of lookback periods in months
        skip_periods : int
            Number of recent periods to skip (default 1)
            
        Returns
        -------
        Dict[int, pd.DataFrame]
            Dictionary mapping lookback -> signal DataFrame
        """
        print("Computing momentum signals...")
        
        signals = {}
        
        for window in lookback_windows:
            print(f"  Computing {window}-month momentum...")
            
            signal_df = pd.DataFrame(index=self.monthly_returns.index,
                                     columns=self.monthly_returns.columns)
            
            for date_idx in range(window + skip_periods, len(self.monthly_returns)):
                date = self.monthly_returns.index[date_idx]
                
                for ticker in self.monthly_returns.columns:
                    returns_series = self.monthly_returns[ticker].iloc[:date_idx]
                    
                    if len(returns_series) >= window + skip_periods:
                        # Compute cumulative return over lookback window, skipping most recent month
                        lookback_returns = returns_series.iloc[-(window + skip_periods):-skip_periods]
                        
                        # Cumulative return as product of (1+R)
                        cum_return = (1 + lookback_returns).prod() - 1
                        signal_df.loc[date, ticker] = cum_return
            
            signals[window] = signal_df.astype(float)
        
        self.signals = signals
        return signals
    
    def compute_cross_sectional_ranks(self, signals: Dict[int, pd.DataFrame]) -> Dict[int, pd.DataFrame]:
        """
        Compute cross-sectional ranks for each signal at each time period.
        
        Parameters
        ----------
        signals : Dict[int, pd.DataFrame]
            Momentum signals by lookback window
            
        Returns
        -------
        Dict[int, pd.DataFrame]
            Cross-sectional ranks (1 = highest momentum)
        """
        print("Computing cross-sectional ranks...")
        
        ranks = {}
        
        for window, signal_df in signals.items():
            rank_df = signal_df.apply(lambda row: cross_sectional_rank(row, ascending=False), axis=1)
            ranks[window] = rank_df
        
        return ranks
    
    def compute_rank_persistence(self, ranks: Dict[int, pd.DataFrame]) -> Dict[int, float]:
        """
        Compute rank autocorrelation (persistence) for each signal.
        
        Parameters
        ----------
        ranks : Dict[int, pd.DataFrame]
            Rank DataFrames
            
        Returns
        -------
        Dict[int, float]
            Spearman correlation between ranks at t and t+1
        """
        print("Computing rank persistence...")
        
        persistence = {}
        
        for window, rank_df in ranks.items():
            correlations = []
            
            for i in range(len(rank_df) - 1):
                rank_t = rank_df.iloc[i].dropna()
                rank_t1 = rank_df.iloc[i + 1].dropna()
                
                # Get common tickers
                common = rank_t.index.intersection(rank_t1.index)
                
                if len(common) >= 2:
                    corr, _ = stats.spearmanr(rank_t[common], rank_t1[common])
                    if not np.isnan(corr):
                        correlations.append(corr)
            
            persistence[window] = np.mean(correlations) if correlations else np.nan
        
        return persistence
    
    def perform_quintile_analysis(self, signals: Dict[int, pd.DataFrame],
                                   future_returns: pd.DataFrame,
                                   n_quintiles: int = 5) -> Dict[int, pd.DataFrame]:
        """
        Perform quintile analysis: sort by signal, compute subsequent returns by quintile.
        
        Parameters
        ----------
        signals : Dict[int, pd.DataFrame]
            Momentum signals
        future_returns : pd.DataFrame
            Forward returns (typically next month)
        n_quintiles : int
            Number of quintiles
            
        Returns
        -------
        Dict[int, pd.DataFrame]
            Quintile analysis results for each lookback window
        """
        print("Performing quintile analysis...")
        
        quintile_results = {}
        
        for window, signal_df in signals.items():
            quintile_returns = {f'Q{i}': [] for i in range(1, n_quintiles + 1)}
            
            for date in signal_df.index[:-1]:  # Exclude last date (no future return)
                if date not in future_returns.index:
                    continue
                
                signals_at_date = signal_df.loc[date].dropna()
                
                if len(signals_at_date) < n_quintiles:
                    continue
                
                # Assign quintiles (Q1 = highest signal)
                try:
                    quintiles = pd.qcut(signals_at_date.rank(method='first'), 
                                        q=n_quintiles, 
                                        labels=[f'Q{i}' for i in range(1, n_quintiles + 1)])
                except:
                    # If unable to create quintiles, skip
                    continue
                
                # Get next month's returns
                next_date_idx = future_returns.index.get_loc(date) + 1
                if next_date_idx >= len(future_returns):
                    continue
                
                next_date = future_returns.index[next_date_idx]
                next_returns = future_returns.loc[next_date]
                
                # Average return by quintile
                for q in range(1, n_quintiles + 1):
                    q_label = f'Q{q}'
                    tickers_in_q = signals_at_date[quintiles == q_label].index
                    
                    if len(tickers_in_q) > 0:
                        q_return = next_returns[tickers_in_q].mean()
                        if not np.isnan(q_return):
                            quintile_returns[q_label].append(q_return)
            
            # Compute statistics
            results = []
            for q in range(1, n_quintiles + 1):
                q_label = f'Q{q}'
                rets = quintile_returns[q_label]
                
                if len(rets) > 0:
                    mean_ret = np.mean(rets) * 12 * 100  # Annualized %
                    std_ret = np.std(rets) * np.sqrt(12) * 100
                    sharpe = np.mean(rets) / np.std(rets) * np.sqrt(12) if np.std(rets) > 0 else np.nan
                    
                    # Newey-West t-test
                    ret_series = pd.Series(rets)
                    mean_nw, t_stat, p_val = newey_west_ttest(ret_series, lags=4)
                    
                    results.append({
                        'Quintile': q_label,
                        'Mean_Return_%': mean_ret,
                        'Volatility_%': std_ret,
                        'Sharpe': sharpe,
                        't_stat': t_stat,
                        'p_value': p_val,
                        'N_obs': len(rets)
                    })
            
            # Compute Q1-Q5 spread
            if len(quintile_returns['Q1']) > 0 and len(quintile_returns[f'Q{n_quintiles}']) > 0:
                q1_returns = pd.Series(quintile_returns['Q1'])
                q5_returns = pd.Series(quintile_returns[f'Q{n_quintiles}'])
                
                # Align series
                min_len = min(len(q1_returns), len(q5_returns))
                spread = q1_returns.iloc[:min_len].values - q5_returns.iloc[:min_len].values
                
                spread_mean = np.mean(spread) * 12 * 100
                spread_std = np.std(spread) * np.sqrt(12) * 100
                spread_sharpe = np.mean(spread) / np.std(spread) * np.sqrt(12) if np.std(spread) > 0 else np.nan
                
                spread_series = pd.Series(spread)
                _, t_stat_spread, p_val_spread = newey_west_ttest(spread_series, lags=4)
                
                results.append({
                    'Quintile': 'Q1-Q5',
                    'Mean_Return_%': spread_mean,
                    'Volatility_%': spread_std,
                    'Sharpe': spread_sharpe,
                    't_stat': t_stat_spread,
                    'p_value': p_val_spread,
                    'N_obs': len(spread)
                })
            
            quintile_results[window] = pd.DataFrame(results)
        
        return quintile_results
    
    def compute_information_coefficients(self, signals: Dict[int, pd.DataFrame],
                                          future_returns: pd.DataFrame,
                                          rolling_window: int = 36) -> Dict[int, pd.DataFrame]:
        """
        Compute Information Coefficients (IC) and rolling IC statistics.
        
        IC = Spearman correlation between signal rank and subsequent return rank.
        
        Parameters
        ----------
        signals : Dict[int, pd.DataFrame]
            Momentum signals
        future_returns : pd.DataFrame
            Forward returns
        rolling_window : int
            Window for rolling IC statistics (months)
            
        Returns
        -------
        Dict[int, pd.DataFrame]
            IC time series and statistics
        """
        print("Computing Information Coefficients...")
        
        ic_results = {}
        
        for window, signal_df in signals.items():
            ic_series = []
            dates = []
            
            for i, date in enumerate(signal_df.index[:-1]):
                if date not in future_returns.index:
                    continue
                
                signals_at_date = signal_df.loc[date].dropna()
                
                # Get next period returns
                next_date_idx = future_returns.index.get_loc(date) + 1
                if next_date_idx >= len(future_returns):
                    continue
                
                next_date = future_returns.index[next_date_idx]
                next_returns = future_returns.loc[next_date]
                
                # Common tickers
                common = signals_at_date.index.intersection(next_returns.dropna().index)
                
                if len(common) >= 3:
                    ic = compute_information_coefficient(signals_at_date[common], next_returns[common])
                    
                    if not np.isnan(ic):
                        ic_series.append(ic)
                        dates.append(date)
            
            if len(ic_series) > 0:
                ic_df = pd.DataFrame({'IC': ic_series}, index=dates)
                
                # Compute rolling statistics
                ic_df['IC_Rolling_Mean'] = ic_df['IC'].rolling(rolling_window, min_periods=12).mean()
                ic_df['IC_Rolling_Std'] = ic_df['IC'].rolling(rolling_window, min_periods=12).std()
                ic_df['IC_IR'] = ic_df['IC_Rolling_Mean'] / ic_df['IC_Rolling_Std']
                
                ic_results[window] = ic_df
        
        return ic_results
    
    def plot_ic_time_series(self, ic_results: Dict[int, pd.DataFrame], 
                            save_path: str = 'results/exp1_ic_timeseries.png') -> None:
        """
        Plot IC time series for all lookback windows.
        
        Parameters
        ----------
        ic_results : Dict[int, pd.DataFrame]
            IC results from compute_information_coefficients
        save_path : str
            Path to save plot
        """
        fig, axes = plt.subplots(len(ic_results), 1, figsize=(14, 3 * len(ic_results)))
        
        if len(ic_results) == 1:
            axes = [axes]
        
        for idx, (window, ic_df) in enumerate(sorted(ic_results.items())):
            ax = axes[idx]
            
            ax.plot(ic_df.index, ic_df['IC'], alpha=0.3, label='IC', color='blue')
            ax.plot(ic_df.index, ic_df['IC_Rolling_Mean'], label=f'36M Rolling Mean', 
                   color='darkblue', linewidth=2)
            ax.axhline(0, color='black', linestyle='--', linewidth=0.8)
            ax.fill_between(ic_df.index, 0, ic_df['IC_Rolling_Mean'], alpha=0.2)
            
            ax.set_title(f'{window}-Month Momentum Signal: Information Coefficient', fontsize=12, fontweight='bold')
            ax.set_ylabel('IC')
            ax.legend(loc='best')
            ax.grid(True, alpha=0.3)
        
        plt.xlabel('Date')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"IC time series plot saved to {save_path}")
    
    def plot_quintile_returns(self, quintile_results: Dict[int, pd.DataFrame],
                              save_path: str = 'results/exp1_quintile_returns.png') -> None:
        """
        Plot quintile returns for all lookback windows.
        
        Parameters
        ----------
        quintile_results : Dict[int, pd.DataFrame]
            Quintile analysis results
        save_path : str
            Path to save plot
        """
        fig, axes = plt.subplots(1, len(quintile_results), figsize=(5 * len(quintile_results), 6))
        
        if len(quintile_results) == 1:
            axes = [axes]
        
        for idx, (window, df) in enumerate(sorted(quintile_results.items())):
            ax = axes[idx]
            
            # Exclude spread from bar plot
            plot_df = df[df['Quintile'] != 'Q1-Q5'].copy()
            
            colors = ['darkgreen' if x > 0 else 'darkred' for x in plot_df['Mean_Return_%']]
            
            bars = ax.bar(plot_df['Quintile'], plot_df['Mean_Return_%'], color=colors, alpha=0.7, edgecolor='black')
            
            # Add significance stars
            for i, (_, row) in enumerate(plot_df.iterrows()):
                if row['p_value'] < 0.01:
                    stars = '***'
                elif row['p_value'] < 0.05:
                    stars = '**'
                elif row['p_value'] < 0.10:
                    stars = '*'
                else:
                    stars = ''
                
                if stars:
                    ax.text(i, row['Mean_Return_%'] + 0.3, stars, ha='center', fontsize=12, fontweight='bold')
            
            ax.axhline(0, color='black', linestyle='-', linewidth=0.8)
            ax.set_title(f'{window}-Month Momentum\nQuintile Returns', fontsize=12, fontweight='bold')
            ax.set_ylabel('Annualized Return (%)')
            ax.set_xlabel('Quintile (Q1 = Highest Momentum)')
            ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Quintile returns plot saved to {save_path}")


def run_experiment_1(monthly_returns: pd.DataFrame, results_dir: str = 'results') -> Dict:
    """
    Run complete Experiment 1 analysis.
    
    Parameters
    ----------
    monthly_returns : pd.DataFrame
        Monthly returns for all indices
    results_dir : str
        Directory to save results
        
    Returns
    -------
    Dict
        Dictionary containing all results
    """
    print("\n" + "="*80)
    print("EXPERIMENT 1: Signal Construction and Momentum-Based Ranking")
    print("="*80 + "\n")
    
    constructor = MomentumSignalConstructor(monthly_returns)
    
    # Step 1: Compute momentum signals
    lookback_windows = [1, 3, 6, 12]
    signals = constructor.compute_momentum_signals(lookback_windows=lookback_windows, skip_periods=1)
    
    # Step 2: Compute cross-sectional ranks
    ranks = constructor.compute_cross_sectional_ranks(signals)
    
    # Step 3: Compute rank persistence
    persistence = constructor.compute_rank_persistence(ranks)
    
    print("\nRank Persistence (Autocorrelation):")
    for window, corr in sorted(persistence.items()):
        print(f"  {window:2d}-month: {corr:.4f}")
    
    # Step 4: Quintile analysis
    quintile_results = constructor.perform_quintile_analysis(signals, monthly_returns)
    
    print("\nQuintile Analysis Results:")
    for window, df in sorted(quintile_results.items()):
        print(f"\n{window}-Month Momentum:")
        print(df.to_string(index=False))
    
    # Step 5: Information Coefficients
    ic_results = constructor.compute_information_coefficients(signals, monthly_returns)
    
    print("\nInformation Coefficient Statistics:")
    ic_summary = {}
    for window, ic_df in sorted(ic_results.items()):
        mean_ic = ic_df['IC'].mean()
        std_ic = ic_df['IC'].std()
        ic_ir = mean_ic / std_ic if std_ic > 0 else np.nan
        
        ic_summary[window] = {
            'Mean_IC': mean_ic,
            'Std_IC': std_ic,
            'IC_IR': ic_ir,
            'N_obs': len(ic_df)
        }
        
        print(f"  {window:2d}-month: Mean IC={mean_ic:.4f}, Std={std_ic:.4f}, IR={ic_ir:.4f}")
    
    # Step 6: Generate plots
    constructor.plot_ic_time_series(ic_results, f'{results_dir}/exp1_ic_timeseries.png')
    constructor.plot_quintile_returns(quintile_results, f'{results_dir}/exp1_quintile_returns.png')
    
    # Compile results
    results = {
        'signals': signals,
        'ranks': ranks,
        'rank_persistence': persistence,
        'quintile_results': quintile_results,
        'ic_results': ic_results,
        'ic_summary': ic_summary
    }
    
    print("\n" + "="*80)
    print("EXPERIMENT 1 COMPLETE")
    print("="*80 + "\n")
    
    return results
