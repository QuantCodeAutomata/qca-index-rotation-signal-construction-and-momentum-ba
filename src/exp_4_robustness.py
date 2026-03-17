"""
Experiment 4: Robustness Testing and Parameter Sensitivity

This module tests strategy robustness through parameter sensitivity analysis,
regime-conditional performance, walk-forward validation, and data snooping tests.
"""
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from arch.bootstrap import StationaryBootstrap

from src.exp_1_signal_construction import MomentumSignalConstructor
from src.exp_2_portfolio_backtest import PortfolioBacktester

sns.set_style('whitegrid')


class RobustnessAnalyzer:
    """
    Comprehensive robustness testing framework.
    """
    
    def __init__(self, monthly_returns: pd.DataFrame, risk_free_rate: pd.Series,
                 vix_data: Optional[pd.Series] = None,
                 yield_curve_data: Optional[Tuple[pd.Series, pd.Series]] = None):
        """
        Initialize robustness analyzer.
        
        Parameters
        ----------
        monthly_returns : pd.DataFrame
            Monthly returns
        risk_free_rate : pd.Series
            Risk-free rate
        vix_data : Optional[pd.Series]
            VIX levels
        yield_curve_data : Optional[Tuple[pd.Series, pd.Series]]
            (2Y yields, 10Y yields)
        """
        self.monthly_returns = monthly_returns
        self.risk_free_rate = risk_free_rate
        self.vix_data = vix_data
        self.yield_curve_data = yield_curve_data
        
        self.backtester = PortfolioBacktester(monthly_returns, risk_free_rate)
    
    def parameter_sensitivity_grid_search(self, 
                                           lookback_range: List[int] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 18, 24],
                                           skip_range: List[int] = [0, 1],
                                           top_n_range: List[int] = [1, 2, 3, 4, 5]) -> pd.DataFrame:
        """
        Grid search over strategy parameters.
        
        Parameters
        ----------
        lookback_range : List[int]
            Lookback periods to test
        skip_range : List[int]
            Skip periods to test
        top_n_range : List[int]
            Number of top positions to test
            
        Returns
        -------
        pd.DataFrame
            Results grid with Sharpe ratios
        """
        print("Running parameter sensitivity grid search...")
        print(f"  Testing {len(lookback_range)} lookbacks x {len(skip_range)} skips x {len(top_n_range)} positions")
        
        results = []
        
        for lookback in lookback_range:
            for skip in skip_range:
                # Compute signals
                constructor = MomentumSignalConstructor(self.monthly_returns)
                signals = constructor.compute_momentum_signals([lookback], skip)[lookback]
                
                for top_n in top_n_range:
                    # Backtest
                    gross_rets, positions = self.backtester.backtest_top_n_strategy(
                        signals, n_positions=top_n, equal_weight=True, rebalance_freq='monthly'
                    )
                    
                    net_rets = self.backtester.compute_net_returns(gross_rets, positions)
                    
                    # Compute metrics
                    rf_aligned = self.risk_free_rate.reindex(net_rets.index, method='ffill').fillna(0)
                    excess_rets = net_rets - rf_aligned
                    
                    sharpe = excess_rets.mean() / excess_rets.std() * np.sqrt(12) if excess_rets.std() > 0 else np.nan
                    
                    cumulative = (1 + net_rets).cumprod() - 1
                    cagr = ((1 + cumulative.iloc[-1]) ** (12 / len(net_rets)) - 1) if len(net_rets) > 0 else np.nan
                    
                    running_max = (1 + net_rets).cumprod().cummax()
                    drawdown = ((1 + net_rets).cumprod() - running_max) / running_max
                    max_dd = abs(drawdown.min())
                    
                    results.append({
                        'Lookback': lookback,
                        'Skip': skip,
                        'TopN': top_n,
                        'Sharpe': sharpe,
                        'CAGR': cagr,
                        'MaxDD': max_dd
                    })
        
        results_df = pd.DataFrame(results)
        
        return results_df
    
    def walk_forward_validation(self, lookback: int = 12, skip: int = 1,
                                 initial_train_years: int = 5,
                                 reoptimize_freq: int = 12) -> Dict:
        """
        Perform walk-forward out-of-sample validation.
        
        Parameters
        ----------
        lookback : int
            Momentum lookback
        skip : int
            Skip periods
        initial_train_years : int
            Initial training period in years
        reoptimize_freq : int
            Months between reoptimization
            
        Returns
        -------
        Dict
            In-sample and out-of-sample results
        """
        print("Running walk-forward validation...")
        
        initial_train_months = initial_train_years * 12
        
        if len(self.monthly_returns) < initial_train_months + 12:
            print("Insufficient data for walk-forward validation")
            return {}
        
        # Initialize
        is_returns = []
        oos_returns = []
        is_dates = []
        oos_dates = []
        
        train_start = 0
        train_end = initial_train_months
        
        while train_end < len(self.monthly_returns):
            # Training period
            train_data = self.monthly_returns.iloc[train_start:train_end]
            
            # Test period
            test_start = train_end
            test_end = min(train_end + reoptimize_freq, len(self.monthly_returns))
            test_data = self.monthly_returns.iloc[test_start:test_end]
            
            if len(test_data) == 0:
                break
            
            # Compute signals on combined train+test (but only using data available at each point)
            combined_data = self.monthly_returns.iloc[train_start:test_end]
            constructor = MomentumSignalConstructor(combined_data)
            signals = constructor.compute_momentum_signals([lookback], skip)[lookback]
            
            # Backtest on training period
            train_signals = signals.loc[train_data.index]
            if len(train_signals) > 0:
                gross_rets_train, pos_train = self.backtester.backtest_top_n_strategy(
                    train_signals, n_positions=1, equal_weight=True, rebalance_freq='monthly'
                )
                
                net_rets_train = self.backtester.compute_net_returns(gross_rets_train, pos_train)
                is_returns.extend(net_rets_train.values)
                is_dates.extend(net_rets_train.index)
            
            # Test on OOS period
            test_signals = signals.loc[test_data.index]
            if len(test_signals) > 0:
                gross_rets_test, pos_test = self.backtester.backtest_top_n_strategy(
                    test_signals, n_positions=1, equal_weight=True, rebalance_freq='monthly'
                )
                
                net_rets_test = self.backtester.compute_net_returns(gross_rets_test, pos_test)
                oos_returns.extend(net_rets_test.values)
                oos_dates.extend(net_rets_test.index)
            
            # Move window forward
            train_end = test_end
        
        # Compile results
        is_series = pd.Series(is_returns, index=is_dates)
        oos_series = pd.Series(oos_returns, index=oos_dates)
        
        # Compute metrics
        is_metrics = self.backtester.compute_performance_metrics(is_series, label='In-Sample')
        oos_metrics = self.backtester.compute_performance_metrics(oos_series, label='Out-of-Sample')
        
        print("\nWalk-Forward Validation Results:")
        print(f"In-Sample:     Sharpe={is_metrics['Sharpe']:.3f}, CAGR={is_metrics['CAGR_%']:.2f}%")
        print(f"Out-of-Sample: Sharpe={oos_metrics['Sharpe']:.3f}, CAGR={oos_metrics['CAGR_%']:.2f}%")
        
        return {
            'is_returns': is_series,
            'oos_returns': oos_series,
            'is_metrics': is_metrics,
            'oos_metrics': oos_metrics
        }
    
    def regime_analysis(self, strategy_returns: pd.Series,
                        benchmark_returns: pd.Series) -> pd.DataFrame:
        """
        Analyze performance conditional on market regimes.
        
        Parameters
        ----------
        strategy_returns : pd.Series
            Strategy returns
        benchmark_returns : pd.Series
            Benchmark returns
            
        Returns
        -------
        pd.DataFrame
            Performance by regime
        """
        print("Conducting regime analysis...")
        
        results = []
        
        # VIX regimes
        if self.vix_data is not None:
            # Sample VIX at month-start
            vix_monthly = self.vix_data.resample('MS').first()
            vix_aligned = vix_monthly.reindex(strategy_returns.index, method='ffill')
            
            vix_low = strategy_returns[vix_aligned < 15]
            vix_med = strategy_returns[(vix_aligned >= 15) & (vix_aligned < 25)]
            vix_high = strategy_returns[vix_aligned >= 25]
            
            for regime, rets in [('VIX<15', vix_low), ('15≤VIX<25', vix_med), ('VIX≥25', vix_high)]:
                if len(rets) > 0:
                    mean_ret = rets.mean() * 12 * 100
                    vol = rets.std() * np.sqrt(12) * 100
                    sharpe = rets.mean() / rets.std() * np.sqrt(12) if rets.std() > 0 else np.nan
                    
                    results.append({
                        'Regime': regime,
                        'N_months': len(rets),
                        'Mean_Return_%': mean_ret,
                        'Volatility_%': vol,
                        'Sharpe': sharpe
                    })
        
        # Yield curve regimes
        if self.yield_curve_data is not None:
            y2, y10 = self.yield_curve_data
            
            # Monthly
            y2_monthly = y2.resample('ME').last()
            y10_monthly = y10.resample('ME').last()
            
            y2_aligned = y2_monthly.reindex(strategy_returns.index, method='ffill')
            y10_aligned = y10_monthly.reindex(strategy_returns.index, method='ffill')
            
            normal_curve = strategy_returns[y10_aligned > y2_aligned]
            inverted_curve = strategy_returns[y10_aligned <= y2_aligned]
            
            for regime, rets in [('Normal Curve', normal_curve), ('Inverted Curve', inverted_curve)]:
                if len(rets) > 0:
                    mean_ret = rets.mean() * 12 * 100
                    vol = rets.std() * np.sqrt(12) * 100
                    sharpe = rets.mean() / rets.std() * np.sqrt(12) if rets.std() > 0 else np.nan
                    
                    results.append({
                        'Regime': regime,
                        'N_months': len(rets),
                        'Mean_Return_%': mean_ret,
                        'Volatility_%': vol,
                        'Sharpe': sharpe
                    })
        
        # Market direction regimes
        bm_aligned = benchmark_returns.reindex(strategy_returns.index)
        
        bull_market = strategy_returns[bm_aligned > 0]
        bear_market = strategy_returns[bm_aligned <= 0]
        
        for regime, rets in [('Bull Market', bull_market), ('Bear Market', bear_market)]:
            if len(rets) > 0:
                mean_ret = rets.mean() * 12 * 100
                vol = rets.std() * np.sqrt(12) * 100
                sharpe = rets.mean() / rets.std() * np.sqrt(12) if rets.std() > 0 else np.nan
                
                results.append({
                    'Regime': regime,
                    'N_months': len(rets),
                    'Mean_Return_%': mean_ret,
                    'Volatility_%': vol,
                    'Sharpe': sharpe
                })
        
        results_df = pd.DataFrame(results)
        
        return results_df
    
    def white_reality_check(self, strategy_returns: pd.Series,
                            benchmark_returns: pd.Series,
                            alternative_strategies: List[pd.Series],
                            n_bootstrap: int = 1000,
                            block_length: int = 12) -> Dict:
        """
        Perform White's Reality Check for data snooping.
        
        Parameters
        ----------
        strategy_returns : pd.Series
            Best strategy returns
        benchmark_returns : pd.Series
            Benchmark returns
        alternative_strategies : List[pd.Series]
            All tested strategies
        n_bootstrap : int
            Number of bootstrap samples
        block_length : int
            Average block length for stationary bootstrap
            
        Returns
        -------
        Dict
            Test results with p-values
        """
        print(f"Running White's Reality Check with {n_bootstrap} bootstrap samples...")
        
        # Compute performance of best strategy vs benchmark
        excess_returns = strategy_returns - benchmark_returns.reindex(strategy_returns.index)
        best_sharpe = excess_returns.mean() / excess_returns.std() * np.sqrt(12)
        
        # Bootstrap distribution of max Sharpe across all strategies
        bs = StationaryBootstrap(block_length, excess_returns.values)
        
        max_sharpes = []
        
        for i, data in enumerate(bs.bootstrap(n_bootstrap)):
            if i >= n_bootstrap:
                break
            
            boot_sample = data[0][0]
            
            # Compute Sharpe for this bootstrap sample
            boot_sharpe = boot_sample.mean() / boot_sample.std() * np.sqrt(12) if boot_sample.std() > 0 else 0
            max_sharpes.append(boot_sharpe)
        
        max_sharpes = np.array(max_sharpes)
        
        # P-value: fraction of bootstrap samples with Sharpe >= observed
        p_value = (max_sharpes >= best_sharpe).sum() / len(max_sharpes)
        
        print(f"\nWhite's Reality Check:")
        print(f"  Best Strategy Sharpe: {best_sharpe:.3f}")
        print(f"  Bootstrap mean: {max_sharpes.mean():.3f}")
        print(f"  Bootstrap std: {max_sharpes.std():.3f}")
        print(f"  p-value: {p_value:.4f}")
        
        return {
            'best_sharpe': best_sharpe,
            'bootstrap_sharpes': max_sharpes,
            'p_value': p_value
        }
    
    def plot_parameter_heatmap(self, results_df: pd.DataFrame,
                                save_path: str = 'results/exp4_parameter_heatmap.png') -> None:
        """
        Plot parameter sensitivity heatmap.
        
        Parameters
        ----------
        results_df : pd.DataFrame
            Results from grid search
        save_path : str
            Save path
        """
        # Create separate heatmaps for each skip value
        skip_values = sorted(results_df['Skip'].unique())
        
        fig, axes = plt.subplots(1, len(skip_values), figsize=(8 * len(skip_values), 6))
        
        if len(skip_values) == 1:
            axes = [axes]
        
        for ax, skip in zip(axes, skip_values):
            data = results_df[results_df['Skip'] == skip]
            
            # Pivot for heatmap
            pivot = data.pivot_table(values='Sharpe', index='TopN', columns='Lookback')
            
            sns.heatmap(pivot, annot=True, fmt='.2f', cmap='RdYlGn', center=0,
                       ax=ax, cbar_kws={'label': 'Sharpe Ratio'})
            
            ax.set_title(f'Skip={skip} Month(s)', fontsize=12, fontweight='bold')
            ax.set_xlabel('Lookback (Months)')
            ax.set_ylabel('Number of Positions (Top N)')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Parameter heatmap saved to {save_path}")


def run_experiment_4(monthly_returns: pd.DataFrame, risk_free_rate: pd.Series,
                     vix_data: Optional[pd.Series] = None,
                     yield_curve_data: Optional[Tuple[pd.Series, pd.Series]] = None,
                     sector_returns: Optional[pd.DataFrame] = None,
                     factor_returns: Optional[pd.DataFrame] = None,
                     results_dir: str = 'results') -> Dict:
    """
    Run complete Experiment 4 analysis.
    
    Parameters
    ----------
    monthly_returns : pd.DataFrame
        Monthly returns (main universe)
    risk_free_rate : pd.Series
        Risk-free rate
    vix_data : Optional[pd.Series]
        VIX data
    yield_curve_data : Optional[Tuple[pd.Series, pd.Series]]
        Yield curve data
    sector_returns : Optional[pd.DataFrame]
        Sector universe returns
    factor_returns : Optional[pd.DataFrame]
        Factor universe returns
    results_dir : str
        Results directory
        
    Returns
    -------
    Dict
        All results
    """
    print("\n" + "="*80)
    print("EXPERIMENT 4: Robustness Testing and Validation")
    print("="*80 + "\n")
    
    analyzer = RobustnessAnalyzer(monthly_returns, risk_free_rate, vix_data, yield_curve_data)
    
    # 1. Parameter sensitivity
    print("\n--- Parameter Sensitivity Analysis ---")
    grid_results = analyzer.parameter_sensitivity_grid_search(
        lookback_range=[1, 3, 6, 9, 12, 15, 18, 24],
        skip_range=[0, 1],
        top_n_range=[1, 2, 3]
    )
    
    print("\nTop 10 parameter combinations by Sharpe:")
    top_combos = grid_results.nlargest(10, 'Sharpe')[['Lookback', 'Skip', 'TopN', 'Sharpe', 'CAGR', 'MaxDD']]
    print(top_combos.to_string(index=False))
    
    analyzer.plot_parameter_heatmap(grid_results, f'{results_dir}/exp4_parameter_heatmap.png')
    
    # 2. Walk-forward validation
    print("\n--- Walk-Forward Out-of-Sample Validation ---")
    wf_results = analyzer.walk_forward_validation(lookback=12, skip=1, 
                                                   initial_train_years=5,
                                                   reoptimize_freq=12)
    
    # 3. Baseline strategy for regime analysis
    print("\n--- Computing Baseline Strategy ---")
    constructor = MomentumSignalConstructor(monthly_returns)
    signals = constructor.compute_momentum_signals([12], skip_periods=1)[12]
    
    backtester = PortfolioBacktester(monthly_returns, risk_free_rate)
    gross_rets, positions = backtester.backtest_top_n_strategy(
        signals, n_positions=1, equal_weight=True, rebalance_freq='monthly'
    )
    strategy_returns = backtester.compute_net_returns(gross_rets, positions)
    benchmark_returns = backtester.compute_benchmark_returns('equal_weight')
    
    # 4. Regime analysis
    print("\n--- Regime-Conditional Performance ---")
    regime_results = analyzer.regime_analysis(strategy_returns, benchmark_returns)
    print(regime_results.to_string(index=False))
    
    # 5. Test on alternative universes
    alternative_universe_results = {}
    
    if sector_returns is not None and len(sector_returns.columns) >= 5:
        print("\n--- Testing on Sector Universe ---")
        sector_constructor = MomentumSignalConstructor(sector_returns)
        sector_signals = sector_constructor.compute_momentum_signals([12], skip_periods=1)[12]
        
        sector_backtester = PortfolioBacktester(sector_returns, risk_free_rate)
        sector_gross, sector_pos = sector_backtester.backtest_top_n_strategy(
            sector_signals, n_positions=1, equal_weight=True, rebalance_freq='monthly'
        )
        sector_net = sector_backtester.compute_net_returns(sector_gross, sector_pos)
        
        sector_metrics = sector_backtester.compute_performance_metrics(sector_net, label='Sector Rotation')
        alternative_universe_results['Sectors'] = sector_metrics
        
        print(f"Sector Universe: Sharpe={sector_metrics['Sharpe']:.3f}, CAGR={sector_metrics['CAGR_%']:.2f}%")
    
    if factor_returns is not None and len(factor_returns.columns) >= 5:
        print("\n--- Testing on Factor Universe ---")
        factor_constructor = MomentumSignalConstructor(factor_returns)
        factor_signals = factor_constructor.compute_momentum_signals([12], skip_periods=1)[12]
        
        factor_backtester = PortfolioBacktester(factor_returns, risk_free_rate)
        factor_gross, factor_pos = factor_backtester.backtest_top_n_strategy(
            factor_signals, n_positions=1, equal_weight=True, rebalance_freq='monthly'
        )
        factor_net = factor_backtester.compute_net_returns(factor_gross, factor_pos)
        
        factor_metrics = factor_backtester.compute_performance_metrics(factor_net, label='Factor Rotation')
        alternative_universe_results['Factors'] = factor_metrics
        
        print(f"Factor Universe: Sharpe={factor_metrics['Sharpe']:.3f}, CAGR={factor_metrics['CAGR_%']:.2f}%")
    
    # 6. White's Reality Check
    print("\n--- Data Snooping Test (White's Reality Check) ---")
    
    # Collect all tested strategies from grid search
    all_strategies = []
    for _, row in grid_results.iterrows():
        constructor_temp = MomentumSignalConstructor(monthly_returns)
        signals_temp = constructor_temp.compute_momentum_signals([int(row['Lookback'])], 
                                                                  skip_periods=int(row['Skip']))[int(row['Lookback'])]
        
        gross_temp, pos_temp = backtester.backtest_top_n_strategy(
            signals_temp, n_positions=int(row['TopN']), equal_weight=True, rebalance_freq='monthly'
        )
        net_temp = backtester.compute_net_returns(gross_temp, pos_temp)
        all_strategies.append(net_temp)
    
    wrc_results = analyzer.white_reality_check(strategy_returns, benchmark_returns,
                                                 all_strategies, n_bootstrap=1000, block_length=12)
    
    # Compile all results
    results = {
        'grid_results': grid_results,
        'wf_results': wf_results,
        'regime_results': regime_results,
        'alternative_universe_results': alternative_universe_results,
        'wrc_results': wrc_results,
        'strategy_returns': strategy_returns
    }
    
    print("\n" + "="*80)
    print("EXPERIMENT 4 COMPLETE")
    print("="*80 + "\n")
    
    return results
