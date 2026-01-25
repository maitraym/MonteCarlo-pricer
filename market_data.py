import yfinance as yf
import numpy as np
import pandas as pd

def fetch_market_data(ticker_symbol, risk_free_ticker="^TNX"):
    """
    Fetches real-time market data for a given ticker.
    
    Parameters:
    ticker_symbol (str): The stock ticker (e.g., 'AAPL')
    risk_free_ticker (str): Ticker for risk-free rate proxy (default 10-Year Treasury ^TNX)
    
    Returns:
    dict: {
        'price': float (current price),
        'sigma': float (annualized volatility),
        'r': float (risk-free rate decimal),
        'error': str (optional error message)
    }
    """
    try:
        if not ticker_symbol:
            return {'error': "Please enter a ticker symbol."}
            
        ticker = yf.Ticker(ticker_symbol)
        
        # 1. Get Current Price
        # Try fast info first, then history
        try:
            current_price = ticker.fast_info['last_price']
        except:
            hist = ticker.history(period='1d')
            if hist.empty:
                 return {'error': f"Could not fetch data for {ticker_symbol}"}
            current_price = hist['Close'].iloc[-1]
            
        # 2. Calculate Historical Volatility (1 Year)
        hist_1y = ticker.history(period="1y")
        if hist_1y.empty:
             return {'error': "Not enough history for volatility calculation."}
             
        # Log returns
        hist_1y['Log_Ret'] = np.log(hist_1y['Close'] / hist_1y['Close'].shift(1))
        
        # Standard deviation of log returns * sqrt(252)
        daily_std = hist_1y['Log_Ret'].std()
        sigma = daily_std * np.sqrt(252)
        
        # 3. Get Risk-Free Rate
        # Use 10-Year Treasury Yield as proxy
        try:
            tnx = yf.Ticker(risk_free_ticker)
            tnx_hist = tnx.history(period="1d")
            if not tnx_hist.empty:
                r = tnx_hist['Close'].iloc[-1] / 100.0 # Convert percentage to decimal
            else:
                r = 0.045 # Default fallback
        except:
            r = 0.045 # Default fallback
            
        return {
            'S0': current_price,
            'sigma': sigma,
            'r': r,
            'error': None
        }
        
    except Exception as e:
        return {'error': str(e)}
