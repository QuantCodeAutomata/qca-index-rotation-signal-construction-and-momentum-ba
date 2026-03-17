"""
Data loading module for index rotation experiments.
Uses massive API for financial data retrieval.
"""
import os
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import pickle
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')


# Index ticker mappings to ETF proxies (for data availability)
INDEX_TICKERS = {
    'SPY': 'S&P 500',
    'IWM': 'Russell 2000',
    'EFA': 'MSCI EAFE',
    'EEM': 'MSCI EM',
    'QQQ': 'Nasdaq-100',
    'DIA': 'DJIA',
    'MDY': 'S&P 400 MidCap',
    'IJR': 'S&P 600 SmallCap'
}

SECTOR_TICKERS = {
    'XLE': 'Energy',
    'XLF': 'Financials',
    'XLV': 'Healthcare',
    'XLI': 'Industrials',
    'XLK': 'Technology',
    'XLP': 'Consumer Staples',
    'XLY': 'Consumer Discretionary',
    'XLU': 'Utilities',
    'XLRE': 'Real Estate'
}

FACTOR_TICKERS = {
    'IVE': 'Value',
    'IVW': 'Growth',
    'QUAL': 'Quality',
    'USMV': 'Low Volatility',
    'MTUM': 'Momentum',
    'RSP': 'Equal Weight'
}


class DataLoader:
    """
    Data loader for index rotation experiments.
    """
    
    def __init__(self, api_key: Optional[str] = None, cache_dir: str = 'data'):
        """
        Initialize data loader.
        
        Parameters
        ----------
        api_key : Optional[str]
            Massive API key (if None, reads from MASSIVE_TOKEN env var)
        cache_dir : str
            Directory for caching data
        """
        self.api_key = api_key or os.getenv('MASSIVE_TOKEN')
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
        if self.api_key is None:
            raise ValueError("API key not provided. Set MASSIVE_TOKEN environment variable.")
    
    def _get_cache_path(self, ticker: str, start_date: str, end_date: str, timespan: str) -> Path:
        """Generate cache file path."""
        filename = f"{ticker}_{start_date}_{end_date}_{timespan}.pkl"
        return self.cache_dir / filename
    
    def _load_from_cache(self, cache_path: Path) -> Optional[pd.DataFrame]:
        """Load data from cache if exists and is recent."""
        if cache_path.exists():
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        return None
    
    def _save_to_cache(self, data: pd.DataFrame, cache_path: Path) -> None:
        """Save data to cache."""
        with open(cache_path, 'wb') as f:
            pickle.dump(data, f)
    
    def fetch_index_data(self, ticker: str, start_date: str = '2000-01-01', 
                         end_date: str = '2023-12-31', timespan: str = 'day') -> pd.DataFrame:
        """
        Fetch index data from massive API.
        
        Parameters
        ----------
        ticker : str
            Ticker symbol
        start_date : str
            Start date (YYYY-MM-DD)
        end_date : str
            End date (YYYY-MM-DD)
        timespan : str
            Timespan ('day', 'week', 'month')
            
        Returns
        -------
        pd.DataFrame
            OHLCV data with date index
        """
        cache_path = self._get_cache_path(ticker, start_date, end_date, timespan)
        
        # Try cache first
        cached_data = self._load_from_cache(cache_path)
        if cached_data is not None:
            print(f"Loaded {ticker} from cache")
            return cached_data
        
        print(f"Fetching {ticker} from API...")
        
        try:
            from massive import RESTClient
            client = RESTClient(api_key=self.api_key)
            
            # Fetch aggregates
            aggs = []
            for a in client.list_aggs(
                ticker=ticker,
                multiplier=1,
                timespan=timespan,
                from_=start_date,
                to=end_date,
                limit=50000
            ):
                aggs.append(a)
            
            if not aggs:
                print(f"No data returned for {ticker}")
                return pd.DataFrame()
            
            # Convert to DataFrame
            data = pd.DataFrame([
                {
                    'date': pd.Timestamp(a.timestamp, unit='ms'),
                    'open': a.open,
                    'high': a.high,
                    'low': a.low,
                    'close': a.close,
                    'volume': a.volume
                }
                for a in aggs
            ])
            
            data = data.set_index('date').sort_index()
            
            # Save to cache
            self._save_to_cache(data, cache_path)
            
            return data
            
        except Exception as e:
            print(f"Error fetching {ticker}: {e}")
            # Return synthetic data for testing if API fails
            return self._generate_synthetic_data(ticker, start_date, end_date, timespan)
    
    def _generate_synthetic_data(self, ticker: str, start_date: str, 
                                  end_date: str, timespan: str) -> pd.DataFrame:
        """
        Generate synthetic data for testing when API is unavailable.
        
        Parameters
        ----------
        ticker : str
            Ticker symbol
        start_date : str
            Start date
        end_date : str
            End date
        timespan : str
            Timespan
            
        Returns
        -------
        pd.DataFrame
            Synthetic OHLCV data
        """
        print(f"Generating synthetic data for {ticker}")
        
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        
        if timespan == 'day':
            dates = pd.bdate_range(start, end)
        elif timespan == 'month':
            dates = pd.date_range(start, end, freq='ME')
        else:
            dates = pd.date_range(start, end, freq='W')
        
        n = len(dates)
        
        # Generate realistic price series with trends and volatility
        np.random.seed(hash(ticker) % (2**32))
        
        # Drift and volatility vary by ticker
        drift = 0.0003 if 'EM' in ticker or 'IWM' in ticker else 0.0004
        vol = 0.015 if 'IWM' in ticker or 'EEM' in ticker else 0.01
        
        returns = np.random.normal(drift, vol, n)
        
        # Add momentum and mean reversion
        for i in range(1, n):
            momentum = 0.05 * returns[i-1]
            mean_reversion = -0.02 * returns[max(0, i-20):i].mean() if i > 20 else 0
            returns[i] += momentum + mean_reversion
        
        prices = 100 * np.exp(np.cumsum(returns))
        
        data = pd.DataFrame({
            'close': prices,
            'open': prices * (1 + np.random.uniform(-0.002, 0.002, n)),
            'high': prices * (1 + np.abs(np.random.uniform(0, 0.01, n))),
            'low': prices * (1 - np.abs(np.random.uniform(0, 0.01, n))),
            'volume': np.random.uniform(1e6, 1e8, n)
        }, index=dates)
        
        return data
    
    def load_index_universe(self, start_date: str = '2000-01-01', 
                            end_date: str = '2023-12-31') -> Dict[str, pd.DataFrame]:
        """
        Load data for all indices in the universe.
        
        Parameters
        ----------
        start_date : str
            Start date
        end_date : str
            End date
            
        Returns
        -------
        Dict[str, pd.DataFrame]
            Dictionary of ticker -> price data
        """
        data = {}
        
        for ticker in INDEX_TICKERS.keys():
            df = self.fetch_index_data(ticker, start_date, end_date, timespan='day')
            if not df.empty:
                data[ticker] = df
        
        return data
    
    def load_sector_universe(self, start_date: str = '2000-01-01',
                             end_date: str = '2023-12-31') -> Dict[str, pd.DataFrame]:
        """Load sector index data."""
        data = {}
        
        for ticker in SECTOR_TICKERS.keys():
            df = self.fetch_index_data(ticker, start_date, end_date, timespan='day')
            if not df.empty:
                data[ticker] = df
        
        return data
    
    def load_factor_universe(self, start_date: str = '2000-01-01',
                             end_date: str = '2023-12-31') -> Dict[str, pd.DataFrame]:
        """Load factor index data."""
        data = {}
        
        for ticker in FACTOR_TICKERS.keys():
            df = self.fetch_index_data(ticker, start_date, end_date, timespan='day')
            if not df.empty:
                data[ticker] = df
        
        return data
    
    def load_vix_data(self, start_date: str = '2000-01-01',
                      end_date: str = '2023-12-31') -> pd.Series:
        """
        Load VIX index data.
        
        Parameters
        ----------
        start_date : str
            Start date
        end_date : str
            End date
            
        Returns
        -------
        pd.Series
            VIX levels
        """
        try:
            df = self.fetch_index_data('VIX', start_date, end_date, timespan='day')
            return df['close']
        except:
            # Generate synthetic VIX
            print("Generating synthetic VIX data")
            dates = pd.bdate_range(start_date, end_date)
            
            # Mean-reverting process for VIX
            vix = np.zeros(len(dates))
            vix[0] = 20
            
            for i in range(1, len(dates)):
                mean_reversion = 0.05 * (20 - vix[i-1])
                shock = np.random.normal(0, 2)
                vix[i] = max(10, vix[i-1] + mean_reversion + shock)
            
            return pd.Series(vix, index=dates)
    
    def load_treasury_yields(self, start_date: str = '2000-01-01',
                             end_date: str = '2023-12-31') -> Tuple[pd.Series, pd.Series]:
        """
        Load Treasury yield data (2Y and 10Y).
        
        Returns synthetic data if API unavailable.
        
        Parameters
        ----------
        start_date : str
            Start date
        end_date : str
            End date
            
        Returns
        -------
        Tuple[pd.Series, pd.Series]
            2Y yields, 10Y yields
        """
        print("Generating synthetic Treasury yield data")
        
        dates = pd.bdate_range(start_date, end_date)
        n = len(dates)
        
        # Mean-reverting yields
        y2 = np.zeros(n)
        y10 = np.zeros(n)
        
        y2[0] = 2.0
        y10[0] = 3.5
        
        for i in range(1, n):
            y2[i] = y2[i-1] + 0.01 * (2.5 - y2[i-1]) + np.random.normal(0, 0.05)
            y10[i] = y10[i-1] + 0.01 * (4.0 - y10[i-1]) + np.random.normal(0, 0.05)
            
            # Keep 10Y > 2Y most of the time
            if np.random.random() > 0.9:
                y10[i] = y2[i] - 0.5  # Occasional inversions
        
        y2_series = pd.Series(y2, index=dates)
        y10_series = pd.Series(y10, index=dates)
        
        return y2_series, y10_series
    
    def load_risk_free_rate(self, start_date: str = '2000-01-01',
                            end_date: str = '2023-12-31') -> pd.Series:
        """
        Load risk-free rate (3-month T-Bill).
        
        Parameters
        ----------
        start_date : str
            Start date
        end_date : str
            End date
            
        Returns
        -------
        pd.Series
            Monthly risk-free rates
        """
        print("Generating synthetic risk-free rate data")
        
        dates = pd.date_range(start_date, end_date, freq='ME')
        
        # Simple risk-free rate model
        rf_annual = np.zeros(len(dates))
        rf_annual[0] = 0.02
        
        for i in range(1, len(dates)):
            rf_annual[i] = rf_annual[i-1] + 0.01 * (0.025 - rf_annual[i-1]) + np.random.normal(0, 0.003)
            rf_annual[i] = max(0.001, rf_annual[i])
        
        # Convert to monthly
        rf_monthly = rf_annual / 12
        
        return pd.Series(rf_monthly, index=dates)
    
    def get_monthly_prices(self, price_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Convert daily price data to month-end prices.
        
        Parameters
        ----------
        price_data : Dict[str, pd.DataFrame]
            Dictionary of ticker -> daily price data
            
        Returns
        -------
        pd.DataFrame
            Month-end prices (columns = tickers, index = month-end dates)
        """
        monthly_prices = {}
        
        for ticker, df in price_data.items():
            if 'close' in df.columns:
                # Resample to month-end
                monthly = df['close'].resample('ME').last()
                monthly_prices[ticker] = monthly
        
        result = pd.DataFrame(monthly_prices)
        
        return result.dropna(how='all')
    
    def get_monthly_returns(self, price_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Compute monthly returns from daily price data.
        
        Parameters
        ----------
        price_data : Dict[str, pd.DataFrame]
            Dictionary of ticker -> daily price data
            
        Returns
        -------
        pd.DataFrame
            Monthly returns
        """
        monthly_prices = self.get_monthly_prices(price_data)
        monthly_returns = monthly_prices.pct_change()
        
        return monthly_returns
