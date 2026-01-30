import yfinance as yf
import pandas as pd
import numpy as np
from typing import Tuple, List

def apply_strategy(
    z_score: np.ndarray, 
    data: pd.DataFrame, 
    dynamic_beta: np.ndarray, 
    threshold: float = 2.0, 
    stop_loss_z: float = 4.0, 
    vix_strategy: bool = True
) -> Tuple[List[pd.Timestamp], List[float]]:
    """
    Apply a trading strategy based on the z-score and dynamic beta.

    Args:
        z_score (np.ndarray): Array of z-scores.
        data (pd.DataFrame): DataFrame containing stock prices (columns should verify ['KO', 'PEP']).
        dynamic_beta (np.ndarray): Array of dynamic beta values corresponding to data rows.
        threshold (float): Z-score threshold for entering a position.
        stop_loss_z (float): Z-score threshold for stop loss.
        vix_strategy (bool): If True, only trades when VIX > 15.

    Returns:
        dates (list): List of dates corresponding to the simulation.
        history_nav (list): List of Net Asset Values (NAV) over time.
    """

    initial_capital = 10000.0
    cash = initial_capital

    # Download VIX data
    # Note: Fetching data inside the loop/function is generally discouraged for speed/purity,
    # but kept here to match original logic's self-containment, though ideally should be injected.
    start_date = data.index[0].strftime('%Y-%m-%d')
    end_date = data.index[-1].strftime('%Y-%m-%d')
    
    # Simple check to avoid errors if VIX download fails or returns empty
    try:
        vix_df = yf.download("VIX", start=start_date, end=end_date, progress=False)
        # Handle yfinance multi-level column issues if present
        if isinstance(vix_df.columns, pd.MultiIndex):
            try:
                vix_data = vix_df["Close"]
            except KeyError:
                # If structure is different, try to just take the first column or flatten
                vix_data = vix_df.iloc[:, 0]
        else:
             if "Close" in vix_df.columns:
                 vix_data = vix_df["Close"]
             else:
                 vix_data = vix_df
                 
        # Reindex VIX to match data index to handle missing days/mismatches
        vix_data = vix_data.reindex(data.index, method='ffill').fillna(0)
        
    except Exception as e:
        print(f"Warning: Could not download VIX data: {e}. Disabling VIX strategy.")
        vix_strategy = False
        vix_data = pd.Series(0, index=data.index)

    
    # Portfolio State
    position = 0 # 0: Neutral, 1: Long Spread, -1: Short Spread
    shares_ko = 0
    shares_pep = 0
    
    history_nav = [] 
    dates = []

    # Ensure inputs are aligned
    # We iterate by index
    for i in range(len(z_score)):
        current_date = data.index[i]
        
        # Prices
        price_ko = data["KO"].iloc[i]
        price_pep = data["PEP"].iloc[i]
        
        # 1. Update NAV (Mark-to-Market)
        # NAV = Cash + Value of Stocks held
        current_nav = cash + (shares_ko * price_ko) + (shares_pep * price_pep)
        history_nav.append(current_nav)
        dates.append(current_date)
        
        # VIX check
        if vix_strategy:
            # Handle potential Series/scalar issues with reindexed vix
            curr_vix_val = vix_data.iloc[i]
            if isinstance(curr_vix_val, pd.Series):
                curr_vix_val = curr_vix_val.iloc[0]
            vix_condition = curr_vix_val > 15
        else:
            vix_condition = True # if strategy disabled, we ignore VIX constraint (always True condition to proceed? logic inverted in original: 'if vix > 15 or not vix_strategy')
            # Original logic: if current_vix.iloc[i] > 15 or not vix_strategy:
            # So if vix_strategy is False, we Trade.
            # If vix_strategy is True, we only Trade if VIX > 15.
        
        # 2. Trading Logic
        current_z = z_score[i]
        current_beta = dynamic_beta[i]
        
        # --- Enter Position ---
        if position == 0:
            if vix_condition or not vix_strategy:
                if current_z < -threshold:
                    # LONG SPREAD : Buy KO, Sell PEP
                    position = 1
                    # Invest entire capital on Long leg (KO)
                    shares_ko = int(current_nav / price_ko)
                    shares_pep = -int(shares_ko * current_beta) # Negative means short

                    # Cash impact
                    cash -= (shares_ko * price_ko) 
                    cash -= (shares_pep * price_pep) # We receive cash for short

                elif current_z > threshold:
                    # SHORT SPREAD : Sell KO, Buy PEP
                    position = -1
                    shares_ko = -int(current_nav / price_ko) # Short
                    shares_pep = int(abs(shares_ko) * current_beta)

                    cash -= (shares_ko * price_ko) # Receive cash
                    cash -= (shares_pep * price_pep) # Pay cash
        
        # --- Exit Position (Take Profit OR Stop Loss) ---
        elif position != 0:
            
            # Condition A : TAKE PROFIT (Return to the mean)
            take_profit = abs(current_z) < 0.1
            
            # Condition B : STOP LOSS
            stop_loss = False
            if position == 1 and current_z < -stop_loss_z:
                stop_loss = True
            elif position == -1 and current_z > stop_loss_z:
                stop_loss = True
            
            if take_profit or stop_loss:
                cash += (shares_ko * price_ko) 
                cash += (shares_pep * price_pep) 
                shares_ko = 0
                shares_pep = 0
                position = 0

    return dates, history_nav
