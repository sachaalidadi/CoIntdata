import yfinance as yf
import pandas as pd

def load_data(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """
    Download historical data for the given tickers.
    
    Args:
        tickers: List of ticker symbols (e.g. ['KO', 'PEP'])
        start: Start date string (YYYY-MM-DD)
        end: End date string (YYYY-MM-DD)
        
    Returns:
        pd.DataFrame: Adjusted Close prices for the tickers.
    """
    print(f"Downloading data for {tickers} from {start} to {end}...")
    # With auto_adjust=True and "Close", the prices are adjusted for dividends and splits
    data = yf.download(tickers, start=start, end=end, auto_adjust=True)
    
    # Handle the structure of downloaded data (sometimes MultiIndex if >1 ticker)
    if isinstance(data.columns, pd.MultiIndex):
        # If 'Close' is a level, select it. 
        # yfinance structure varies by version. Assuming 'Close' is the field we want.
        # Recent yfinance often returns columns as Ticker symbols directly if auto_adjust=True is used properly or 'Close' if explicitly asked.
        # But in the original code: data = yf.download(..., auto_adjust=True)["Close"]
        # Let's replicate this safety:
        try:
             data = data["Close"]
        except KeyError:
            pass # Maybe it's already just the close prices if auto_adjust=True returned a specific shape?
            
    data = data.dropna()
    return data
