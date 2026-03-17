# Index Rotation Signal Construction and Momentum-Based Ranking

This repository implements a comprehensive quantitative study on index rotation strategies based on momentum signals, multi-factor enhancements, and robustness testing.

## Overview

The research consists of four interconnected experiments:

1. **Experiment 1**: Index Rotation Signal Construction and Momentum-Based Ranking
2. **Experiment 2**: Index Rotation Portfolio Construction and Backtested Performance
3. **Experiment 3**: Multi-Factor Signal Enhancement with Value, Volatility, and Trend Filters
4. **Experiment 4**: Robustness Testing, Parameter Sensitivity, and Out-of-Sample Validation

## Repository Structure

```
.
├── src/
│   ├── data_loader.py              # Data collection using massive API
│   ├── exp_1_signal_construction.py # Momentum signal generation and ranking
│   ├── exp_2_portfolio_backtest.py  # Portfolio strategies and backtesting
│   ├── exp_3_multifactor.py         # Multi-factor signal enhancement
│   ├── exp_4_robustness.py          # Robustness and sensitivity analysis
│   └── utils.py                     # Utility functions
├── tests/
│   ├── test_data_loader.py
│   ├── test_exp_1.py
│   ├── test_exp_2.py
│   ├── test_exp_3.py
│   └── test_exp_4.py
├── results/
│   └── RESULTS.md                   # All experiment results
├── data/
│   └── [cached data files]
├── run_experiments.py               # Main script to run all experiments
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

Set the MASSIVE_TOKEN environment variable for data access:

```bash
export MASSIVE_TOKEN="your_api_key_here"
```

## Usage

Run all experiments:

```bash
python run_experiments.py
```

Run individual experiments:

```bash
python -m src.exp_1_signal_construction
python -m src.exp_2_portfolio_backtest
python -m src.exp_3_multifactor
python -m src.exp_4_robustness
```

Run tests:

```bash
pytest tests/ -v
```

## Results

All experiment results, metrics, and visualizations are saved in the `results/` directory. See `results/RESULTS.md` for a comprehensive summary.

## Methodology

This implementation strictly follows the academic methodology described in the experiment specifications:

- **Data Period**: January 2000 - December 2023
- **Rebalancing**: Monthly (last trading day)
- **Signal Construction**: Multiple momentum lookback windows (1, 3, 6, 12 months)
- **Performance Metrics**: CAGR, Sharpe, Sortino, Calmar, Max Drawdown, Alpha, Beta, Information Ratio
- **Statistical Tests**: Newey-West t-tests, Jobson-Korkie tests, White's Reality Check
- **Transaction Costs**: Realistic assumptions (0.10-0.30% per switch)

## License

MIT License
